"""Calibrate a shared W8A8 down mask, then qualify fixed AND mixed widths.

All candidate layer masks are frozen before evaluating benchmark or held-out
text. Shared masks keep precision consistent across the measured batch sizes.
Mixed histories exercise shape changes and unmeasured fallback widths in the
same executor, but are not equivalent to HTTP scheduler testing.
"""
import argparse
import gc
import math
import os
from pathlib import Path
import subprocess
import sys

from benchmarks.benchmark_cross_engine import digest,save
from benchmarks.run_linux_batch_numerics import run_layout,select_trial,quality_summary,compare_logits,groups
from benchmarks.run_linux_fp16_comparison import ROOT,configure_linux_threading
from benchmarks.run_linux_fused_w8a8_ablation import runtime_probe,activation as regular_activation
from benchmarks.run_linux_paired_decode_ablation import overrides,activated,logit_gate,nll_gate,WIDTHS
from benchmarks.run_linux_idle_coalesce import qualified_proof
from benchmarks.run_linux_native_w4a8_model import matches,candidate_nll,CAL_KEYS
from benchmarks.run_linux_g32_mlp_model import nll,timings,timing_gate,release
from benchmarks.run_linux_g32_mlp_selective import calibration_prompts,sensitivity,acceptable
from benchmarks.run_linux_w8a8_decode_model import proof_case
from benchmarks.run_linux_value_attention import heldout_windows
from benchmarks.profile_linux_smooth_w8a8 import load_profile_model
from benchmarks.run_sglang_comparison import baseline,load
from isocline_infer.models.w8a8_decode_policy import SMALL_GATE,NATIVE_DOWN
from isocline_infer.models.w8a8_decode_selective import normalize,activate_plan,check_calls,rank_layers

STEPS=6
BUDGETS=(4,8,12,16,20,22)
MIXED_WIDTHS=(32,16,4,1,8,2)
# 31 decode steps: all supported widths and two fallback widths recur.
SCHEDULE=tuple(MIXED_WIDTHS[i%len(MIXED_WIDTHS)] for i in range(31))


def previous_valid(q,manifest,model,proof,tuned,native):
    try:
        if (q["complete"] is not True or q["model"]!=str(model) or q["runtime"]!=proof["runtime"]
                or q["workload_sha256"]!=digest(manifest) or q["prompt_ids_sha256"]!=proof["prompt_ids_sha256"]
                or any(q["calibration"][k]!=proof["calibration"][k] for k in CAL_KEYS)
                or q["source_commits"]!={k:v["commit"] for k,v in (("paired",proof),("tuned",tuned),("native",native))}):
            return False
        for b in (1,4):
            if ("both" not in q["qualified"][str(b)] or q["results"][str(b)]["both"]["passed"] is not True
                    or not candidate_nll(q["nll"][str(b)]["off"],q["nll"][str(b)]["both"])
                    or len(q["timings"][str(b)])!=2):
                return False
            for t in q["timings"][str(b)]:
                if not timing_gate(t["reference_before"]["median_decode_step_ms"],
                        t["reference_after"]["median_decode_step_ms"],t["both"]["median_decode_step_ms"])["passed"]:
                    return False
        return all(not q["qualified"][str(b)] and q["results"][str(b)]["down"]["passed"] is False for b in (16,32))
    except (KeyError,TypeError,ValueError,ZeroDivisionError):
        return False


def choose_candidates(profiles):
    passed=sorted((p for p in profiles if p["passed"]),key=lambda p:p["budget"])
    if not passed:
        return []
    top=passed[-1]
    if len(passed)==1:
        return [top]
    second=min(passed[:-1],key=lambda p:(abs(p["budget"]-.6*top["budget"]),p["budget"]))
    return [top,second]


def changes(plan,widths):
    return any((plan["gate_up"] and b in SMALL_GATE) or
               (plan["down"] and b in NATIVE_DOWN) for b in widths)


def quality_gate(r,count,plan,widths,*,calibration=False):
    if not changes(plan,widths):
        return (r["checkpoints"]==count and r["exact_logit_rows"]==count
                and r["max_abs_error"]==0 and r["top1_mismatches"]==0)
    return acceptable(r,count,calibration=calibration)


def mixed_history(torch,model,prompts,*,teacher=None,reference=None,actual=False):
    """32 requests, changing decode width, 31 replays per request.

    Fixed-history mode uses the reference's generated tokens; actual mode
    uses 992 known labels. A fresh executor is created for every invocation.
    """
    from isocline_infer.engine.batch import BatchItem
    from isocline_infer.engine.batch_executor import BatchedModelExecutor
    from torch.nn.functional import cross_entropy
    if len(prompts)!=32 or any(len(p)<(160 if actual else 128) for p in prompts):
        raise ValueError("Invalid mixed prompt geometry")
    if not actual and any(len(p)!=128 for p in prompts):
        raise ValueError("Require exact fixed prompt length")
    if (teacher is None)!=(reference is None) or (actual and teacher is not None):
        raise ValueError("Invalid mixed teacher state")
    ref_mode=teacher is None and not actual
    ex=BatchedModelExecutor(model,num_blocks=1024,block_size=16)
    states=[]
    rows=[]
    loss=0.
    tokens=0
    if ref_mode:
        teacher=[[None]*32 for _ in range(32)]
        reference=torch.empty((32,32,model.config.vocab_size),dtype=torch.float16,device="cpu")
    def observe(logits,lo,hi,step):
        nonlocal loss,tokens
        if logits.shape!=(hi-lo,model.config.vocab_size) or not torch.isfinite(logits).all().item():
            raise RuntimeError("Invalid mixed logits")
        if actual:
            if step:
                labels=torch.tensor([prompts[i][128+step] for i in range(lo,hi)],
                                    device=logits.device,dtype=torch.long)
                loss+=cross_entropy(logits.float(),labels,reduction="sum").item()
                tokens+=hi-lo
        elif ref_mode:
            reference[step,lo:hi].copy_(logits.detach().cpu())
            teacher[step][lo:hi]=logits.argmax(1).cpu().tolist()
        else:
            rows.extend(compare_logits(torch,logits,reference[step,lo:hi],lo,step))
    try:
        for i in range(32):
            states.append(ex.create_request(f"mixed-{i}"))
        out=ex.execute_batch([BatchItem(s,p[:128]) for s,p in zip(states,prompts)],greedy=False)
        observe(out,0,32,0)
        for step,b in enumerate(SCHEDULE,1):
            for lo,hi in groups(32,b):
                batch=[BatchItem(states[i],[prompts[i][127+step] if actual else teacher[step-1][i]],is_decode=True)
                       for i in range(lo,hi)]
                out=ex.execute_batch(batch,greedy=False)
                observe(out,lo,hi,step)
        graph=ex.decode_graphs.stats()
        expected=sum(32//b for b in SCHEDULE)
        if graph["replays"]!=expected or graph["greedy_replays"] or any(s.length!=159 for s in states):
            raise RuntimeError(f"Wrong mixed graph geometry: {graph}, expected={expected}")
        if actual:
            if tokens!=992:
                raise RuntimeError("Missing mixed NLL labels")
            return dict(tokens=tokens,nll=loss/tokens,graph=graph)
        return (teacher,reference,graph) if ref_mode else (rows,graph)
    finally:
        release(ex,states)
        del ex
        gc.collect()
        torch.cuda.empty_cache()


def run(a,manifest,prior,proof,tuned,native,previous,commit):
    from run_isocline_infer_v2 import plan,clean_environment
    from isocline_infer.models.w8a8_policy import TUNED_GEMM_FLAG
    settings=plan("small-fp16",model_path=a.model_path)["environment"]
    settings.update(overrides("paired"),**{TUNED_GEMM_FLAG:"1","ISOCLINE_INFER_IDLE_COALESCE_MS":"0"})
    env=clean_environment(os.environ,settings)
    os.environ.clear()
    os.environ.update(env)
    import torch
    from isocline_infer.models.tokenizer import Tokenizer
    from isocline_infer.models.weight_loader import load_model
    from isocline_infer.kernels.preload import preload_cuda_extensions
    from isocline_infer.models.experimental_decode import reset_stats as reset_paired,stats as paired_stats
    from isocline_infer.models.w8a8_model import reset_stats as reset_w8,stats as w8_stats,tuned_stats
    from isocline_infer.models.w8a8_smoothing import CALIBRATION
    from isocline_infer.models.w8a8_decode_model import prepare,activate,stats
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    runtime=runtime_probe()
    if runtime!=proof["runtime"] or any(runtime[k]!=prior[k] for k in runtime):
        raise ValueError("Runtime mismatch")
    tok=Tokenizer(a.model_path)
    prompts=[list(tok.encode_chat(q["messages"])) for q in select_trial(manifest,1)["requests"]]
    if len(prompts)!=32 or any(len(p)!=128 for p in prompts) or digest(prompts)!=proof["prompt_ids_sha256"]:
        raise ValueError("Prompt mismatch")
    heldout=heldout_windows(tok)
    if digest(heldout)!=previous["heldout_sha256"]:
        raise ValueError("Held-out corpus mismatch")
    cal=calibration_prompts(tok,CALIBRATION)
    if {tuple(p) for p in cal}&({tuple(p) for p in prompts}|{tuple(p[:128]) for p in heldout}):
        raise ValueError("Calibration overlap")
    a.output_dir.mkdir(parents=True)
    meta=dict(schema=1,complete=False,model=str(a.model_path),runtime=runtime,commit=commit,
        scope="calibration-ranked shared mask; fixed and mixed histories, NLL, two executor timing sweeps",
        workload_sha256=digest(manifest),prompt_ids_sha256=digest(prompts),heldout_sha256=digest(heldout),
        ranking_prompt_sha256=digest(cal),ranking_steps=STEPS,calibration=proof["calibration"],
        source_commits=dict(previous=previous["commit"],**previous["source_commits"]),
        dispatch=dict(gate=SMALL_GATE,down=NATIVE_DOWN),schedule=list(SCHEDULE),
        single_layer={},calibration_masks=[],frozen_masks={},results={},nll={},timings={},qualified=[])
    def persist(): save(a.output_dir/"summary.json",meta)
    persist()
    model=None
    try:
        model=load_profile_model(torch,load_model,a.model_path)
        if any(model.w8a8_calibration[k]!=proof["calibration"][k] for k in CAL_KEYS):
            raise ValueError("Calibration mismatch")
        preload_cuda_extensions()
        keys=set(model.state_dict())
        added=prepare(model)
        if set(model.state_dict())!=keys or added!=previous["additional_bytes"]:
            raise RuntimeError("Checkpoint keys or packed bytes changed")
        meta["additional_bytes"]=added
        empty=dict(gate_up=[],down=[])
        def choose(mask):
            activate_plan(model,mask)
            reset_paired()
            reset_w8()
        def check(mask,widths):
            s,p,w,t=stats(model),paired_stats(),w8_stats(),tuned_stats()
            required=tuple(f"{b}x256" for b in widths if b in WIDTHS)
            if (not check_calls(s,mask,widths) or not activated(p,"paired",required)
                    or not regular_activation(w,False) or not t["enabled"]):
                raise RuntimeError(f"Backend mismatch: {s}, {p}, {w}, {t}")
            return dict(native=s,paired=p,w8=w,tuned=t)

        # C16/C32 are the batch sizes where all-layer W8 down failed.
        scores={}
        calibration_refs={}
        for b in (16,32):
            print("=== SINGLE LAYER SENSITIVITY C",b,"===",flush=True)
            choose(empty)
            with torch.inference_mode():
                teacher,ref,_=run_layout(torch,model,cal,STEPS,b,b)
            check(empty,(b,))
            calibration_refs[b]=(teacher,ref)
            scores[b]={}
            meta["single_layer"][str(b)]={}
            for i in range(24):
                mask=dict(gate_up=[],down=[i])
                choose(mask)
                with torch.inference_mode():
                    rows,_=run_layout(torch,model,cal,STEPS,b,b,teacher=teacher,reference=ref)
                check(mask,(b,))
                r=sensitivity(rows)
                scores[b][i]=r
                meta["single_layer"][str(b)][str(i)]=r
                persist()
                print("SENSITIVITY",b,i,r["max_relative_rmse"],flush=True)
        ranked=rank_layers(scores)
        meta["ranked_down_layers"]=ranked
        persist()
        for b in (1,4):
            choose(empty)
            with torch.inference_mode():
                teacher,ref,_=run_layout(torch,model,cal[:16],STEPS,b,b)
            check(empty,(b,))
            calibration_refs[b]=(teacher,ref)
        # Shared gate + down masks are chosen on independent calibration data.
        # The gate-only fallback is a legitimate candidate if no down mask passes.
        for budget in (0,*BUDGETS):
            mask=normalize(dict(gate_up=list(range(24)),down=ranked[:budget]))
            profile=dict(budget=budget,mask=mask,widths={})
            for b in WIDTHS:
                pool=cal[:16] if b in (1,4) else cal
                teacher,ref=calibration_refs[b]
                choose(mask)
                with torch.inference_mode():
                    rows,_=run_layout(torch,model,pool,STEPS,b,b,teacher=teacher,reference=ref)
                check(mask,(b,))
                r=sensitivity(rows)
                r["passed"]=quality_gate(r,len(pool)*STEPS,mask,(b,),calibration=True)
                profile["widths"][str(b)]=r
                print("CAL MASK",budget,b,r["passed"],r["max_relative_rmse"],r["min_cosine"],flush=True)
            profile["passed"]=all(r["passed"] for r in profile["widths"].values())
            meta["calibration_masks"].append(profile)
            persist()
        candidates=choose_candidates(meta["calibration_masks"])
        masks={f"p{p['budget']}":p["mask"] for p in candidates}
        meta["frozen_masks"]=masks
        persist()
        del calibration_refs,ref,teacher
        gc.collect()
        if not masks:
            meta["complete"]=True
            return
        # Frozen candidates: independent full-logit and NLL across shape changes.
        for label in (*map(str,WIDTHS),"mixed"):
            b=None if label=="mixed" else int(label)
            widths=MIXED_WIDTHS if b is None else (b,)
            meta["results"][label]={}
            meta["nll"][label]={}
            print("=== VALIDATION",label,"===",flush=True)
            choose(empty)
            with torch.inference_mode():
                if b is None:
                    teacher,ref,g0=mixed_history(torch,model,prompts)
                else:
                    teacher,ref,g0=run_layout(torch,model,prompts,32,b,b)
            a0=check(empty,widths)
            for name,mask in masks.items():
                choose(mask)
                with torch.inference_mode():
                    if b is None:
                        rows,g1=mixed_history(torch,model,prompts,teacher=teacher,reference=ref)
                    else:
                        rows,g1=run_layout(torch,model,prompts,32,b,b,teacher=teacher,reference=ref)
                r=quality_summary(rows,1024)
                r.update(passed=quality_gate(r,1024,mask,widths),reference_activation=a0,candidate_activation=check(mask,widths),
                         reference_graph=g0,candidate_graph=g1)
                meta["results"][label][name]=r
                save(a.output_dir/f"{label}_{name}_rows.json",rows)
                persist()
                print("QUALITY",label,name,r["passed"],r["max_relative_rmse"],r["min_cosine"],flush=True)
            del ref,rows
            gc.collect()
            passed=[name for name,r in meta["results"][label].items() if r["passed"]]
            if passed:
                for name in ("off",*passed):
                    mask=masks.get(name,empty)
                    choose(mask)
                    with torch.inference_mode():
                        r=mixed_history(torch,model,heldout,actual=True) if b is None else nll(torch,model,heldout,b)
                    r["activation"]=check(mask,widths)
                    if name!="off":
                        r["delta_nll"]=r["nll"]-meta["nll"][label]["off"]["nll"]
                        r["passed"]=(candidate_nll(meta["nll"][label]["off"],r) if changes(mask,widths)
                                     else nll_gate(meta["nll"][label]["off"],r,"paired"))
                    meta["nll"][label][name]=r
                    persist()
                    print("NLL",label,name,r["nll"],r.get("delta_nll"),flush=True)
            # Preserve fixed-history teacher only through timing for this width.
            if b is not None:
                ready=[name for name in passed if meta["nll"][label][name]["passed"] and changes(masks[name],widths)]
                sweeps=[]
                meta["timings"][label]=sweeps
                if ready:
                    for order in (ready,list(reversed(ready))):
                        t={}
                        sweeps.append(t)
                        for name in ("reference_before",*order,"reference_after"):
                            mask=masks.get(name,empty)
                            choose(mask)
                            with torch.inference_mode():
                                r=timings(torch,model,prompts,teacher,b)
                            r["activation"]=check(mask,widths)
                            t[name]=r
                            persist()
                            print("TIMING",label,name,r["median_step_tokens_per_second"],flush=True)
                        for name in ready:
                            t[name]["gate"]=timing_gate(t["reference_before"]["median_decode_step_ms"],
                                t["reference_after"]["median_decode_step_ms"],t[name]["median_decode_step_ms"])
                        persist()
            del teacher
        for name,mask in masks.items():
            if not all(meta["results"][label][name]["passed"] and meta["nll"][label].get(name,{}).get("passed")
                       for label in (*map(str,WIDTHS),"mixed")):
                continue
            # Fixed-width performance must pass wherever the plan actually
            # changes dispatch. Gate-only p0 has no high-width native path.
            changed=[str(b) for b in WIDTHS if b in SMALL_GATE or mask["down"]]
            if all(len(meta["timings"].get(label,[]))==2 and
                   all(t[name]["gate"]["passed"] for t in meta["timings"][label]) for label in changed):
                meta["qualified"].append(name)
        meta["complete"]=True
    except Exception as e:
        meta["error"]=repr(e)
        raise
    finally:
        if model is not None and hasattr(model,"w8a8_decode_mode"):
            activate(model,"off")
        persist()
        print("SHARED W8 PLAN QUALIFIED",meta["qualified"],flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("model-path","baseline-dir","paired-proof","tuned-proof","native-proof","full-model-proof","output-dir"):
        p.add_argument("--"+name,type=Path,required=True)
    a=p.parse_args()
    if sys.platform!="linux" or a.output_dir.exists():
        p.error("Linux and fresh output required")
    configure_linux_threading()
    a.model_path=a.model_path.resolve(strict=True)
    manifest,prior,_=baseline(a.baseline_dir,a.model_path)
    proof,tuned,native,previous=[load(f/"summary.json") for f in
            (a.paired_proof,a.tuned_proof,a.native_proof,a.full_model_proof)]
    if (not qualified_proof(proof,manifest,a.model_path) or tuned.get("complete") is not True
            or not tuned.get("qualified") or tuned.get("model")!=str(a.model_path)
            or tuned.get("runtime")!=proof["runtime"] or tuned.get("workload_sha256")!=digest(manifest)
            or set(tuned.get("results",{}))!={str(b) for b in WIDTHS}
            or not all(logit_gate(r,"paired") for r in tuned["results"].values())
            or not nll_gate(tuned["nll"]["reference"],tuned["nll"]["tuned"],"paired")
            or not matches(native,proof,manifest,a.model_path) or native.get("layer")!=12
            or not all(proof_case(native,"gate_up",m) for m in SMALL_GATE)
            or not all(proof_case(native,"down",m) for m in NATIVE_DOWN)
            or not previous_valid(previous,manifest,a.model_path,proof,tuned,native)):
        p.error("Require matching W8A8 projection and full-model evidence")
    commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    for q in (proof,tuned,native,previous):
        subprocess.check_call(["git","merge-base","--is-ancestor",q["commit"],commit],cwd=ROOT)
    run(a,manifest,prior,proof,tuned,native,previous,commit)


if __name__=="__main__":
    main()
