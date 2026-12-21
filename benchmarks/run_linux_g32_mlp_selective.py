"""Mixed FP16/W8/G32 MLP qualification with calibration-only layer ranking.

Measure actual downstream logits of single-layer perturbations, then test
nested masks on calibration data. Freeze at most two masks per batch shape
before running the original fixed-history and independent actual-token gates.
No serving defaults or weight eviction.
"""
import argparse
import gc
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys

from benchmarks.benchmark_cross_engine import digest,save
from benchmarks.run_linux_batch_numerics import run_layout,select_trial,quality_summary
from benchmarks.run_linux_fp16_comparison import ROOT,configure_linux_threading
from benchmarks.run_linux_fused_w8a8_ablation import runtime_probe,activation as regular_activation
from benchmarks.run_linux_paired_decode_ablation import overrides,activated,logit_gate,nll_gate
from benchmarks.run_linux_idle_coalesce import qualified_proof
from benchmarks.run_linux_native_w4a8_model import matches,candidate_nll,CAL_KEYS
from benchmarks.run_linux_g32_mlp_model import measured,nll,timings,timing_gate
from benchmarks.run_linux_value_attention import heldout_windows
from benchmarks.profile_linux_smooth_w8a8 import load_profile_model
from benchmarks.run_sglang_comparison import baseline,load
from isocline_infer.models.w4a8_mlp_policy import GATE,DOWN
from isocline_infer.models.w4a8_mlp_selective import (
    eligible_pairs,mask_for,rank_pairs,check_calls,activate_mask,
)

WIDTHS=(4,16,32)
STEPS=6
BUDGETS={4:(6,12,18,24,30,36,42),16:(6,12,18,24,30,36,42),32:(4,8,12,16,20)}


def kernel_savings(proof,kind,width):
    if not measured(proof,kind,width):
        raise ValueError("Kernel evidence not qualified")
    e,w,n,s=(DOWN if kind=="down" else GATE)[width]
    name=f"{e}_w{w}_m{n}_s{s}" if kind=="down" else f"{e}_w{w}_n{n}_m{s}"
    control="w8" if kind=="gate_up" and width==16 else "fp16"
    r=proof["results"][f"{kind}:{width}:g32"]
    # Conservative per-projection estimate in ms, not full-model timing.
    return min(min(sweep[control+"_before"]["median_ms"],sweep[control+"_after"]["median_ms"])
               -sweep["candidates"][name]["timing"]["median_ms"] for sweep in r["sweeps"])


def calibration_prompts(tok,corpus):
    # All data comes from the original calibration corpus. Rotate and
    # concatenate text to obtain distinct 128-token contexts without using
    # benchmark or held-out text. No validation-derived layer selection.
    rows=[]
    for i in range(32):
        order=corpus if i<len(corpus) else tuple(reversed(corpus))
        start=i%len(corpus)
        content="\n".join(order[(start+j)%len(order)] for j in range(len(order)))
        ids=list(tok.encode_chat([{"role":"user","content":content}]))
        if len(ids)<128:
            raise ValueError("Calibration context is too short")
        rows.append(ids[:128])
    if len({tuple(p) for p in rows})!=32:
        raise ValueError("Duplicate calibration context")
    return rows


def sensitivity(rows):
    r=quality_summary(rows,len(rows))
    r.pop("mismatch_rows",None)
    r["mean_squared_relative_rmse"]=statistics.mean(x["relative_rmse"]**2 for x in rows)
    return r


def acceptable(r,count,*,calibration=False):
    rm,cs,top=(.12,.993,.12) if calibration else (.15,.99,.15)
    return (r["checkpoints"]==count and all(math.isfinite(r[k]) for k in
            ("max_relative_rmse","min_cosine")) and r["max_relative_rmse"]<=rm
            and r["min_cosine"]>=cs and r["top1_mismatches"]<=top*count)


def choose_candidates(profiles):
    # Use CALIBRATION ONLY: highest estimated saving and a smaller
    # qualified mask (roughly half as many projected savings) if available.
    passed=sorted((r for r in profiles if r["passed"]),key=lambda r:r["estimated_saved_ms"])
    if not passed:
        return []
    top=passed[-1]
    smaller=passed[:-1]
    if not smaller:
        return [top]
    target=top["estimated_saved_ms"]*.5
    robust=min(smaller,key=lambda r:(abs(r["estimated_saved_ms"]-target),r["estimated_saved_ms"]))
    return [top,robust]


def prior_valid(q,model,manifest,proof,tuned,gate,split):
    try:
        return (q["complete"] is True and q["model"]==str(model)
            and q["runtime"]==proof["runtime"] and q["workload_sha256"]==digest(manifest)
            and q["prompt_ids_sha256"]==proof["prompt_ids_sha256"]
            and q["calibration"]["calibration_sha256"]==proof["calibration"]["calibration_sha256"]
            and q["mlp_calibration"]["method"]=="balanced_diagonal_raw_fp16"
            and q["mlp_calibration"]["covariance_mix"]==.25
            and q["source_commits"]=={k:v["commit"] for k,v in
                                        (("paired",proof),("tuned",tuned),("gate",gate),("split",split))}
            and set(q["qualified"])=={"1","4","16","32"}
            and not any(q["qualified"].values())
            and q["results"]["1"]["both"]["passed"] is True
            and all(r["passed"] is False for b in WIDTHS for r in q["results"][str(b)].values()))
    except (KeyError,TypeError):
        return False


def run(a,manifest,prior,proof,tuned,gate,split,previous,commit):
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
    from isocline_infer.models.w4a8_mlp_model import collect,prepare,activate,stats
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
        raise ValueError("Heldout data mismatch")
    cal=calibration_prompts(tok,CALIBRATION)
    if {tuple(p) for p in cal}&({tuple(p) for p in prompts}|{tuple(p[:128]) for p in heldout}):
        raise ValueError("Calibration and evaluation overlap")
    a.output_dir.mkdir(parents=True)
    meta=dict(schema=1,complete=False,model=str(a.model_path),runtime=runtime,commit=commit,
              scope="calibration-only sensitivity and frozen masks; fixed-history quality, actual-token NLL, warm executor, not HTTP",
              workload_sha256=digest(manifest),prompt_ids_sha256=digest(prompts),heldout_sha256=digest(heldout),
              ranking_prompt_sha256=digest(cal),ranking_steps=STEPS,calibration=proof["calibration"],
              source_commits=dict(previous=previous["commit"],**previous["source_commits"]),
              single_layer={},calibration_masks={},frozen_masks={},results={},nll={},timings={},qualified={})
    def persist(): save(a.output_dir/"summary.json",meta)
    persist()
    model=None
    try:
        model=load_profile_model(torch,load_model,a.model_path)
        if any(model.w8a8_calibration[k]!=proof["calibration"][k] for k in CAL_KEYS):
            raise ValueError("Calibration mismatch")
        preload_cuda_extensions()
        keys=set(model.state_dict())
        moments,calibration=collect(model,a.model_path)
        errors,added=prepare(model,moments)
        del moments
        gc.collect()
        torch.cuda.empty_cache()
        if set(model.state_dict())!=keys or calibration!=previous["mlp_calibration"]:
            raise RuntimeError("Checkpoint keys or calibration changed")
        if added!=previous["additional_bytes"]:
            raise RuntimeError("Packed storage changed")
        meta.update(mlp_calibration=calibration,reconstruction=errors,additional_bytes=added)
        persist()
        empty=mask_for([],4)
        def choose(mask,b):
            activate_mask(model,mask,b)
            reset_paired()
            reset_w8()
        def check(mask,b):
            s,p,w,t=stats(model),paired_stats(),w8_stats(),tuned_stats()
            if (not check_calls(s,mask,b) or not activated(p,"paired",(f"{b}x256",))
                    or not regular_activation(w,False) or not t["enabled"]):
                raise RuntimeError(f"Backend mismatch: {s}, {p}, {w}, {t}")
            return dict(native=s,paired=p,w8=w,tuned=t)
        # Freeze masks for ALL widths before reading any evaluation logits.
        for b in WIDTHS:
            key=str(b)
            print("=== CALIBRATION SENSITIVITY C",b,"===",flush=True)
            pool=cal if b!=4 else cal[:16]
            count=len(pool)*STEPS
            choose(empty,b)
            with torch.inference_mode():
                teacher,ref,_=run_layout(torch,model,pool,STEPS,b,b)
            check(empty,b)
            scores={}
            meta["single_layer"][key]={}
            gains={k:kernel_savings(gate if k=="gate_up" else split,k,b) for k in sorted({k for _,k in eligible_pairs(b)})}
            for i,k in eligible_pairs(b):
                mask=mask_for([(i,k)],b)
                choose(mask,b)
                with torch.inference_mode():
                    rows,_=run_layout(torch,model,pool,STEPS,b,b,teacher=teacher,reference=ref)
                check(mask,b)
                r=sensitivity(rows)
                scores[i,k]=r
                meta["single_layer"][key][f"{i}.{k}"]=r
                persist()
                print("SENSITIVITY",b,i,k,r["max_relative_rmse"],r["mean_squared_relative_rmse"],flush=True)
            ranked=rank_pairs(scores,gains,b)
            profiles=[]
            meta["calibration_masks"][key]=dict(estimated_projection_ms=gains,
                                      ranked=[[i,k] for i,k in ranked],profiles=profiles)
            for budget in BUDGETS[b]:
                pairs=ranked[:budget]
                mask=mask_for(pairs,b)
                choose(mask,b)
                with torch.inference_mode():
                    rows,_=run_layout(torch,model,pool,STEPS,b,b,teacher=teacher,reference=ref)
                check(mask,b)
                r=sensitivity(rows)
                r.update(mask=mask,budget=budget,estimated_saved_ms=sum(gains[k] for _,k in pairs),
                         passed=acceptable(r,count,calibration=True))
                profiles.append(r)
                persist()
                print("CALIBRATION MASK",b,budget,r["passed"],r["max_relative_rmse"],r["min_cosine"],flush=True)
            picks=choose_candidates(profiles)
            meta["frozen_masks"][key]={f"p{r['budget']}":r["mask"] for r in picks}
            persist()
            del ref,teacher
            gc.collect()
        for b in WIDTHS:
            key=str(b)
            masks=meta["frozen_masks"][key]
            meta["results"][key]={}
            meta["nll"][key]={}
            meta["timings"][key]={}
            meta["qualified"][key]=[]
            persist()
            if not masks:
                continue
            print("=== FROZEN MASK VALIDATION C",b,"===",flush=True)
            choose(empty,b)
            with torch.inference_mode():
                teacher,ref,g0=run_layout(torch,model,prompts,32,b,b)
            a0=check(empty,b)
            for label,mask in masks.items():
                choose(mask,b)
                with torch.inference_mode():
                    rows,g1=run_layout(torch,model,prompts,32,b,b,teacher=teacher,reference=ref)
                r=quality_summary(rows,1024)
                r.update(passed=acceptable(r,1024),mask=mask,reference_activation=a0,
                         candidate_activation=check(mask,b),reference_graph=g0,candidate_graph=g1)
                meta["results"][key][label]=r
                save(a.output_dir/f"c{b}_{label}_rows.json",rows)
                persist()
                print("QUALITY",b,label,r["passed"],r["max_relative_rmse"],r["min_cosine"],flush=True)
                del rows
            del ref
            gc.collect()
            candidates=[l for l,r in meta["results"][key].items() if r["passed"]]
            if not candidates:
                continue
            for label in ("off",*candidates):
                mask=empty if label=="off" else masks[label]
                choose(mask,b)
                with torch.inference_mode():
                    r=nll(torch,model,heldout,b)
                r["activation"]=check(mask,b)
                if label!="off":
                    r["delta_nll"]=r["nll"]-meta["nll"][key]["off"]["nll"]
                    r["passed"]=candidate_nll(meta["nll"][key]["off"],r)
                meta["nll"][key][label]=r
                persist()
                print("NLL",b,label,r["nll"],r.get("delta_nll"),flush=True)
            candidates=[l for l in candidates if meta["nll"][key][l]["passed"]]
            if not candidates:
                continue
            sweeps=[]
            meta["timings"][key]=sweeps
            for order in (candidates,list(reversed(candidates))):
                t={}
                sweeps.append(t)
                for label in ("reference_before",*order,"reference_after"):
                    mask=masks.get(label,empty)
                    choose(mask,b)
                    with torch.inference_mode():
                        r=timings(torch,model,prompts,teacher,b)
                    r["activation"]=check(mask,b)
                    t[label]=r
                    persist()
                    print("TIMING",b,label,r["median_step_tokens_per_second"],flush=True)
                for label in candidates:
                    t[label]["gate"]=timing_gate(t["reference_before"]["median_decode_step_ms"],
                        t["reference_after"]["median_decode_step_ms"],t[label]["median_decode_step_ms"])
                persist()
            meta["qualified"][key]=[label for label in candidates if
                                      all(t[label]["gate"]["passed"] for t in sweeps)]
            persist()
        meta["complete"]=True
    except Exception as e:
        meta["error"]=repr(e)
        raise
    finally:
        if model is not None and hasattr(model,"w4a8_mlp_mode"):
            activate(model,"off")
        persist()
        print("G32 SELECTIVE QUALIFIED",meta["qualified"],flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("model-path","baseline-dir","paired-proof","tuned-proof","gate-proof","split-proof",
                 "full-layer-proof","output-dir"):
        p.add_argument("--"+name,type=Path,required=True)
    a=p.parse_args()
    if sys.platform!="linux" or a.output_dir.exists():
        p.error("Linux and fresh output required")
    configure_linux_threading()
    a.model_path=a.model_path.resolve(strict=True)
    manifest,prior,_=baseline(a.baseline_dir,a.model_path)
    proof,tuned,gate,split,previous=[load(f/"summary.json") for f in (
        a.paired_proof,a.tuned_proof,a.gate_proof,a.split_proof,a.full_layer_proof)]
    if (not qualified_proof(proof,manifest,a.model_path) or not tuned.get("complete") or not tuned.get("qualified")
            or tuned.get("runtime")!=proof["runtime"] or tuned.get("workload_sha256")!=digest(manifest)
            or set(tuned.get("results",{}))!={"1","4","16","32"}
            or not all(logit_gate(r,"paired") for r in tuned["results"].values())
            or not nll_gate(tuned["nll"]["reference"],tuned["nll"]["tuned"],"paired")
            or not all(matches(q,proof,manifest,a.model_path) and q.get("layer")==12 for q in (gate,split))
            or not all(measured(gate,"gate_up",m) for m in GATE)
            or not all(measured(split,"down",m) for m in DOWN)
            or not prior_valid(previous,a.model_path,manifest,proof,tuned,gate,split)):
        p.error("Require matching qualified kernels and completed failed full-layer proof")
    commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    for q in (proof,tuned,gate,split,previous):
        subprocess.check_call(["git","merge-base","--is-ancestor",q["commit"],commit],cwd=ROOT)
    run(a,manifest,prior,proof,tuned,gate,split,previous,commit)


if __name__=="__main__":
    main()
