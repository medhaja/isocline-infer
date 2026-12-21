"""Validate a frozen width-adaptive W8A8 plan on new prompts and mixed history.

No new calibration or threshold tuning; select from previously qualified
individual widths, then independently test their joint numerical behavior.
This is executor evidence only, not an HTTP throughput claim.
"""
import argparse
import gc
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

from benchmarks.benchmark_cross_engine import digest,save
from benchmarks.run_linux_batch_numerics import run_layout,select_trial,quality_summary,groups
from benchmarks.run_linux_fp16_comparison import ROOT,configure_linux_threading
from benchmarks.run_linux_fused_w8a8_ablation import runtime_probe,activation as regular_activation
from benchmarks.run_linux_paired_decode_ablation import overrides,activated
from benchmarks.run_linux_idle_coalesce import qualified_proof
from benchmarks.run_linux_native_w4a8_model import candidate_nll,CAL_KEYS
from benchmarks.run_linux_g32_mlp_model import nll,timings,timing_gate,release
from benchmarks.run_linux_g32_mlp_selective import calibration_prompts,acceptable
from benchmarks.run_linux_w8a8_decode_selective import mixed_history,MIXED_WIDTHS,SCHEDULE,check_calls
from benchmarks.run_linux_value_attention import heldout_windows
from benchmarks.profile_linux_smooth_w8a8 import load_profile_model
from benchmarks.run_sglang_comparison import baseline,load
from isocline_infer.models.w8a8_decode_adaptive import WIDTHS,normalize_width_plan,activate_width_plan,check_width_calls


def select_plan(q):
    """Recompute both numerical and paired timing gates; reject missing proof."""
    chosen={}
    for b in WIDTHS:
        label=str(b)
        options=[]
        for name,mask in q["frozen_masks"].items():
            r=q["results"][label][name]
            nl=q["nll"][label]
            sweeps=q["timings"][label]
            if (not r["passed"] or not acceptable(r,1024)
                or name not in nl or not candidate_nll(nl["off"],nl[name])
                or not check_calls(r["candidate_activation"]["native"],mask,(b,))
                or not check_calls(nl[name]["activation"]["native"],mask,(b,))
                or len(sweeps)!=2 or not all(name in t for t in sweeps)):
                continue
            gates=[]
            for t in sweeps:
                if not check_calls(t[name]["activation"]["native"],mask,(b,)):
                    break
                gates.append(timing_gate(t["reference_before"]["median_decode_step_ms"],
                         t["reference_after"]["median_decode_step_ms"],t[name]["median_decode_step_ms"]))
            if len(gates)==2 and all(g["passed"] for g in gates):
                options.append((min(g["min_speedup"] for g in gates),name))
        if not options:
            raise ValueError(f"No qualified mask at width {b}")
        gain,name=max(options)
        chosen[b]=dict(name=name,min_speedup=gain)
    return normalize_width_plan({b:q["frozen_masks"][v["name"]] for b,v in chosen.items()}),chosen


def mixed_timings(torch,model,prompts,teacher):
    """Warm all six graph widths; time only greedy decode, excluding prefill."""
    from isocline_infer.engine.batch import BatchItem
    from isocline_infer.engine.batch_executor import BatchedModelExecutor
    ex=BatchedModelExecutor(model,num_blocks=1024,block_size=16)
    expected=sum(32//b for b in SCHEDULE)
    def wave(w):
        states=[]
        before=ex.decode_graphs.stats()
        elapsed=0.
        try:
            for i in range(32):
                states.append(ex.create_request(f"mixed-timing-{w}-{i}"))
            ex.execute_batch([BatchItem(s,p) for s,p in zip(states,prompts)],greedy=True)
            for step,b in enumerate(SCHEDULE,1):
                for lo,hi in groups(32,b):
                    items=[BatchItem(states[i],[teacher[step-1][i]],is_decode=True) for i in range(lo,hi)]
                    torch.cuda.synchronize()
                    start=time.perf_counter()
                    ids=ex.execute_batch(items,greedy=True)
                    torch.cuda.synchronize()
                    elapsed+=time.perf_counter()-start
                    if ids.shape!=(b,) or ids.dtype!=torch.long:
                        raise RuntimeError("Wrong mixed greedy shape")
            after=ex.decode_graphs.stats()
            if (after["greedy_replays"]-before["greedy_replays"]!=expected
                or after["replays"]-before["replays"]!=expected
                or any(s.length!=159 for s in states)):
                raise RuntimeError("Wrong mixed greedy graph geometry")
            return dict(total_decode_ms=1000*elapsed,captures=after["captures"]-before["captures"])
        finally:
            release(ex,states)
    try:
        warm=wave(0)
        waves=[wave(i) for i in range(1,4)]
        if any(w["captures"] for w in waves):
            raise RuntimeError("Mixed measured wave captured a graph")
        ms=statistics.median(w["total_decode_ms"] for w in waves)
        return dict(warmup=warm,waves=waves,median_decode_step_ms=ms,
                    median_step_tokens_per_second=992000/ms)
    finally:
        del ex
        gc.collect()
        torch.cuda.empty_cache()


def run(a,manifest,prior,proof,q,commit,plan,chosen):
    from run_isocline_infer_v2 import plan as profile,clean_environment
    from isocline_infer.models.w8a8_policy import TUNED_GEMM_FLAG
    settings=profile("small-fp16",model_path=a.model_path)["environment"]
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
    old=[list(tok.encode_chat(r["messages"])) for r in select_trial(manifest,1)["requests"]]
    prompts=[list(tok.encode_chat(r["messages"])) for r in select_trial(manifest,2)["requests"]]
    heldout=heldout_windows(tok)
    cal=calibration_prompts(tok,CALIBRATION)
    if (digest(old)!=q["prompt_ids_sha256"] or digest(heldout)!=q["heldout_sha256"]
        or len(prompts)!=32 or any(len(p)!=128 for p in prompts)
        or {tuple(p) for p in prompts}&{tuple(p[:128]) for p in (*old,*cal,*heldout)}):
        raise ValueError("Prompt geometry, identity or independence mismatch")
    a.output_dir.mkdir(parents=True)
    meta=dict(schema=1,complete=False,qualified=False,model=str(a.model_path),runtime=runtime,commit=commit,
        scope="width-adaptive executor; repeat 2 prompts; reused independent held-out NLL; mixed greedy timing",
        workload_sha256=digest(manifest),prompt_ids_sha256=digest(prompts),heldout_sha256=digest(heldout),
        calibration=proof["calibration"],source_commit=q["commit"],source_commits=q["source_commits"],
        plan=plan,selection=chosen,schedule=list(SCHEDULE),results={},nll={},timings={})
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
        if set(model.state_dict())!=keys or added!=q["additional_bytes"]:
            raise RuntimeError("Checkpoint keys or packed bytes changed")
        meta["additional_bytes"]=added
        def choose(candidate):
            activate_width_plan(model,plan if candidate else {})
            reset_paired()
            reset_w8()
        def check(candidate,widths):
            s,p,w,t=stats(model),paired_stats(),w8_stats(),tuned_stats()
            required=tuple(f"{b}x256" for b in widths if b in WIDTHS)
            if (not check_width_calls(s,plan if candidate else {},widths)
                or not activated(p,"paired",required)
                or not regular_activation(w,False) or not t["enabled"]):
                raise RuntimeError(f"Backend mismatch: {s}, {p}, {w}, {t}")
            return dict(native=s,paired=p,w8=w,tuned=t)

        for label in (*map(str,WIDTHS),"mixed"):
            b=None if label=="mixed" else int(label)
            widths=MIXED_WIDTHS if b is None else (b,)
            choose(False)
            with torch.inference_mode():
                teacher,ref,g0=(mixed_history(torch,model,prompts) if b is None else
                               run_layout(torch,model,prompts,32,b,b))
            a0=check(False,widths)
            choose(True)
            with torch.inference_mode():
                rows,g1=(mixed_history(torch,model,prompts,teacher=teacher,reference=ref) if b is None else
                         run_layout(torch,model,prompts,32,b,b,teacher=teacher,reference=ref))
            r=quality_summary(rows,1024)
            r.update(passed=acceptable(r,1024),reference_activation=a0,candidate_activation=check(True,widths),
                     reference_graph=g0,candidate_graph=g1)
            meta["results"][label]=r
            save(a.output_dir/f"{label}_rows.json",rows)
            del ref,rows
            gc.collect()
            persist()
            print("QUALITY",label,r["passed"],r["max_relative_rmse"],r["min_cosine"],flush=True)
            if not r["passed"]:
                continue
            nl={}
            meta["nll"][label]=nl
            for name,candidate in (("reference",False),("adaptive",True)):
                choose(candidate)
                with torch.inference_mode():
                    result=mixed_history(torch,model,heldout,actual=True) if b is None else nll(torch,model,heldout,b)
                result["activation"]=check(candidate,widths)
                nl[name]=result
            nl["passed"]=candidate_nll(nl["reference"],nl["adaptive"])
            print("NLL",label,nl["passed"],nl["adaptive"]["nll"]-nl["reference"]["nll"],flush=True)
            persist()
            if not nl["passed"]:
                continue
            sweeps=[]
            meta["timings"][label]=sweeps
            for _ in range(2):
                t={}
                sweeps.append(t)
                for name,candidate in (("reference_before",False),("adaptive",True),("reference_after",False)):
                    choose(candidate)
                    with torch.inference_mode():
                        result=(mixed_timings(torch,model,prompts,teacher) if b is None else
                                timings(torch,model,prompts,teacher,b))
                    result["activation"]=check(candidate,widths)
                    t[name]=result
                    print("TIMING",label,name,result["median_step_tokens_per_second"],flush=True)
                    persist()
                t["gate"]=timing_gate(t["reference_before"]["median_decode_step_ms"],
                     t["reference_after"]["median_decode_step_ms"],t["adaptive"]["median_decode_step_ms"])
                persist()
            del teacher
        meta["qualified"]=all(meta["results"][k]["passed"] and meta["nll"].get(k,{}).get("passed") is True
                 and len(meta["timings"].get(k,[]))==2 and all(t["gate"]["passed"] for t in meta["timings"][k])
                 for k in (*map(str,WIDTHS),"mixed"))
        meta["complete"]=True
    except Exception as e:
        meta["error"]=repr(e)
        raise
    finally:
        if model is not None and hasattr(model,"w8a8_decode_mode"):
            activate(model,"off")
        persist()
        print("ADAPTIVE W8 PLAN QUALIFIED",meta["qualified"],flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("model-path","baseline-dir","paired-proof","selective-proof","output-dir"):
        p.add_argument("--"+name,type=Path,required=True)
    a=p.parse_args()
    if sys.platform!="linux" or a.output_dir.exists():
        p.error("Linux and fresh output required")
    configure_linux_threading()
    a.model_path=a.model_path.resolve(strict=True)
    manifest,prior,_=baseline(a.baseline_dir,a.model_path)
    proof=load(a.paired_proof/"summary.json")
    q=load(a.selective_proof/"summary.json")
    if (not qualified_proof(proof,manifest,a.model_path) or q["complete"] is not True
        or q["model"]!=str(a.model_path) or q["runtime"]!=proof["runtime"]
        or q["workload_sha256"]!=digest(manifest) or q["prompt_ids_sha256"]!=proof["prompt_ids_sha256"]
        or any(q["calibration"][k]!=proof["calibration"][k] for k in CAL_KEYS)
        or q["source_commits"]["paired"]!=proof["commit"]):
        p.error("Require matching complete shared-mask evidence")
    commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    for sha in (q["commit"],*q["source_commits"].values()):
        subprocess.check_call(["git","merge-base","--is-ancestor",sha,commit],cwd=ROOT)
    plan,chosen=select_plan(q)
    print("FROZEN WIDTH PLAN",chosen,flush=True)
    run(a,manifest,prior,proof,q,commit,plan,chosen)


if __name__=="__main__":
    main()
