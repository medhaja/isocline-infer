"""Full-model experimental W4A8 qualification, not HTTP serving."""
import argparse
import gc
import json
import math
import os
from pathlib import Path
import subprocess
import sys

from benchmarks.benchmark_cross_engine import digest,save
from benchmarks.run_linux_batch_numerics import select_trial,run_layout,quality_summary
from benchmarks.run_linux_fp16_comparison import ROOT,configure_linux_threading
from benchmarks.run_linux_fused_w8a8_ablation import runtime_probe,activation as regular_activation
from benchmarks.run_linux_paired_decode_ablation import (
    overrides,activated,logit_gate,nll_gate,actual_decode_nll,phase_timings,WIDTHS,
)
from benchmarks.run_linux_idle_coalesce import qualified_proof
from benchmarks.run_linux_value_attention import heldout_windows
from benchmarks.run_paired_kv_gather import paired_summary
from benchmarks.profile_linux_smooth_w8a8 import load_profile_model
from benchmarks.run_sglang_comparison import baseline,load
from isocline_infer.models.w4a8_policy import TILES,G32_TILES,GEOMETRY,expected_shapes

MODES=("head","gate","head_gate")
CAL_KEYS=("calibration_sha256","alpha","projections","tokens")


def candidate_quality(report,mode,b):
    if report["checkpoints"]!=1024:
        return False
    if not expected_shapes(mode,b):
        return logit_gate(report,"paired")
    # Reuse original exploratory W8A8 logit thresholds against the tuned W8A8
    # control. Approximate weight quantization is not an exact logit claim.
    return (report["max_relative_rmse"]<=.15 and report["min_cosine"]>=.99
            and report["top1_mismatches"]<=.15*report["checkpoints"])


def candidate_nll(ref,got):
    return (ref.get("tokens")==got.get("tokens")==992
            and all(math.isfinite(x["nll"]) for x in (ref,got))
            and got["nll"]-ref["nll"]<=.1)


def check_calls(state,mode,b):
    counts=state.get("calls_by_shape",{})
    return (state.get("mode")==mode and set(counts)==expected_shapes(mode,b)
            and all(type(v) is int and v>0 for v in counts.values())
            and state.get("host_calls")==sum(counts.values()))


def matches(q,proof,manifest,model):
    return (q.get("complete") is True and q.get("model")==str(model)
            and q.get("runtime")==proof["runtime"] and q.get("workload_sha256")==digest(manifest)
            and q.get("prompt_sha256",[None])[0]==proof["prompt_ids_sha256"]
            and all(q.get("calibration",{}).get(k)==proof["calibration"][k] for k in CAL_KEYS))


def measurement(q,kind,m,*,strict=True):
    r=q.get("results",{}).get(f"{kind}:{m}:g64",{})
    variant=TILES[(kind,m)]
    k,n=GEOMETRY[kind]
    if (r.get("kind")!=kind or r.get("M")!=m or r.get("K")!=k or r.get("N")!=n
            or r.get("group_size")!=64 or len(r.get("sweeps",[]))!=2):
        return False
    name=("w%d_n%d_m%d" if len(variant)==3 else "w%d_n%d") % variant
    for s in r["sweeps"]:
        row=s.get("candidates",{}).get(name,{})
        if (row.get("status")!="ok" or row.get("kernel_exact") is not True
                or row.get("exact_full_panels")!=[True,True]
                or row.get("exact_oracle_panels")!=[True,True]
                or tuple(row.get("variant",()))!=variant):
            return False
        controls=["w8"]+(["v2"] if len(variant)==3 else [])
        if strict:
            controls.append("v1")
        for c in controls:
            cmp=paired_summary(s[c+"_before"],s[c+"_after"],row["timing"])
            if not cmp["stable"] or not math.isfinite(cmp["speedup"]) or cmp["speedup"]<=1.05:
                return False
    return True


def measurement_g32(q,m):
    """Recompute both repeatability gates; do not trust the ranked list alone."""
    variant=G32_TILES.get(m)
    if variant is None:
        return False
    r=q.get("results",{}).get(f"head:{m}:g32",{})
    if (q.get("complete") is not True or r.get("kind")!="head" or r.get("M")!=m
            or (r.get("K"),r.get("N"))!=GEOMETRY["head"]
            or r.get("group_size")!=32 or len(r.get("sweeps",[]))!=2):
        return False
    e,w,n,mt=variant
    name=f"{e}_w{w}_n{n}_m{mt}"
    try:
        for sweep in r["sweeps"]:
            row=sweep["candidates"][name]
            if (row.get("status")!="ok" or row.get("kernel_exact") is not True
                    or row.get("exact_full_panels")!=[True,True]
                    or row.get("exact_oracle_panels")!=[True,True]
                    or tuple(row.get("variant",()))!=variant):
                return False
            for k in ("w8","ref"):
                cmp=paired_summary(sweep[k+"_before"],sweep[k+"_after"],row["timing"])
                if not cmp["stable"] or not math.isfinite(cmp["speedup"]) or cmp["speedup"]<=1.05:
                    return False
    except (KeyError,TypeError,ValueError,ZeroDivisionError):
        return False
    return True


def qualification_scope(group_size,head32_ready,g32_ready=False):
    if group_size==64:
        return MODES,{"head":head32_ready,"gate":True,"head_gate":head32_ready},"native"
    if group_size==32 and g32_ready:
        return ("head",),{"head":True},"native_g32"
    if group_size in (16,32):
        return ("head",),{"head":False},"triton_reference"
    raise ValueError("Unsupported group size")


def parity(a,manifest,prior,proof,tuned,native,reuse,recheck,commit,g32=None):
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
    from isocline_infer.models.w4a8_model import prepare_w4a8,activate_w4a8,w4a8_stats

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    runtime=runtime_probe()
    if runtime!=proof["runtime"] or any(runtime[k]!=prior[k] for k in runtime):
        raise ValueError("Runtime mismatch")
    tok=Tokenizer(a.model_path)
    prompts=[list(tok.encode_chat(q["messages"])) for q in select_trial(manifest,1)["requests"]]
    if any(len(p)!=128 for p in prompts) or digest(prompts)!=proof["prompt_ids_sha256"]:
        raise ValueError("Prompt mismatch")
    heldout=heldout_windows(tok)
    # Prior G64 M32 evidence was stable against W8/V2 but not V1.
    # Record the recheck separately; never qualify head when it fails.
    head32=measurement(recheck,"head",32)
    modes,ready,backend=qualification_scope(a.group_size,head32,g32 is not None)
    a.output_dir.mkdir(parents=True)
    meta=dict(schema=1,scope="fixed-history logits, 992 actual next-token labels and warm executor timing; not HTTP or task quality",
              model=str(a.model_path),runtime=runtime,commit=commit,
              workload_sha256=digest(manifest),prompt_ids_sha256=digest(prompts),
              heldout_sha256=digest(heldout),calibration=proof["calibration"],
              source_commits={k:v["commit"] for k,v in (("paired",proof),("tuned",tuned),
                    ("native",native),("reuse",reuse),("recheck",recheck))},
              kernel_ready=ready,weight_method="full_hessian_w8_target" if a.calibrated else "maxabs",
              group_size=a.group_size,backend=backend,
              quality_only=backend=="triton_reference",
              covariance_mix=a.covariance_mix,
              complete=False,qualified=[],quality_qualified=[],results={v:{} for v in modes},
              nll={},phase_timings={})
    if g32 is not None:
        meta["source_commits"]["g32"]=g32["commit"]
        meta["g32_dispatch"]=G32_TILES
    def persist(): save(a.output_dir/"summary.json",meta)
    persist()
    model=None
    try:
        model=load_profile_model(torch,load_model,a.model_path)
        if any(model.w8a8_calibration[k]!=proof["calibration"][k] for k in CAL_KEYS):
            raise ValueError("Calibration mismatch")
        preload_cuda_extensions()
        before=torch.cuda.memory_allocated()
        keys=set(model.state_dict())
        if a.calibrated:
            from isocline_infer.models.w4a8_calibration import collect_hessians
            hessians,calibration=collect_hessians(model,a.model_path,group_size=a.group_size,head_only=a.group_size==32)
            meta["w4a8_calibration"]=calibration
            persist()
            added=prepare_w4a8(model,hessians=hessians,row_chunk=a.calibration_row_chunk,
                               group_size=a.group_size,native_g32=g32 is not None,covariance_mix=a.covariance_mix)
            meta["w4a8_calibration"]["reconstruction"]=model.w4a8_calibration
            del hessians
            gc.collect()
            torch.cuda.empty_cache()
        else:
            added=prepare_w4a8(model,group_size=a.group_size,native_g32=g32 is not None)
        if set(model.state_dict())!=keys:
            raise RuntimeError("W4A8 changed checkpoint keys")
        meta.update(additional_w4a8_bytes=added,allocated_delta=torch.cuda.memory_allocated()-before)
        persist()
        def activate(mode):
            activate_w4a8(model,mode)
            reset_paired()
            reset_w8()
        def check(mode,b):
            native_state=w4a8_stats(model)
            p=paired_stats()
            w=w8_stats()
            t=tuned_stats()
            if (native_state.get("backend")!=meta["backend"] or native_state.get("group_size")!=a.group_size
                    or not check_calls(native_state,mode,b) or not activated(p,"paired",(f"{b}x256",))
                    or not regular_activation(w,False) or not t["enabled"]):
                raise RuntimeError(f"Backend mismatch: native={native_state},paired={p},w8={w},tuned={t}")
            return dict(native=native_state,paired=p,w8=w,tuned=t)
        for b in WIDTHS:
            print("=== FIXED HISTORY C",b,"===",flush=True)
            activate("off")
            with torch.inference_mode():
                teacher,ref,g0=run_layout(torch,model,prompts,32,b,b)
            a0=check("off",b)
            for mode in modes:
                activate(mode)
                with torch.inference_mode():
                    rows,g1=run_layout(torch,model,prompts,32,b,b,teacher=teacher,reference=ref)
                r=quality_summary(rows,1024)
                r.update(passed=candidate_quality(r,mode,b),reference_activation=a0,
                         candidate_activation=check(mode,b),reference_graph=g0,candidate_graph=g1)
                meta["results"][mode][str(b)]=r
                save(a.output_dir/f"{mode}_c{b}_rows.json",rows)
                persist()
                print(mode,b,"QUALITY",r["passed"],"TOP1 MISMATCHES",r["top1_mismatches"],
                      "RMSE",r["max_relative_rmse"],"COSINE",r["min_cosine"],flush=True)
                del rows
            del ref
            gc.collect()
        for mode in ("off",*modes):
            activate(mode)
            with torch.inference_mode():
                r=actual_decode_nll(torch,model,heldout,prefix=128)
            r["activation"]=check(mode,32)
            if mode!="off":
                r["delta_nll"]=r["nll"]-meta["nll"]["off"]["nll"]
                r["passed"]=candidate_nll(meta["nll"]["off"],r)
            meta["nll"][mode]=r
            persist()
            print("NLL",mode,r["nll"],r.get("delta_nll"),flush=True)
        meta["quality_qualified"]=[mode for mode in modes
            if all(r["passed"] for r in meta["results"][mode].values()) and meta["nll"][mode]["passed"]]
        meta["qualified"]=[mode for mode in meta["quality_qualified"] if ready[mode]]
        persist()
        if meta["qualified"]:
            for label,mode in (("reference_before","off"),*((m,m) for m in meta["qualified"]),("reference_after","off")):
                activate(mode)
                with torch.inference_mode():
                    r=phase_timings(torch,model,prompts,teacher)
                r["activation"]=check(mode,32)
                meta["phase_timings"][label]=r
                persist()
                print("PHASE",label,r["median_decode_step_ms"],flush=True)
        if g32 is not None and meta["qualified"]:
            times=meta["phase_timings"]
            before=times["reference_before"]["median_decode_step_ms"]
            after=times["reference_after"]["median_decode_step_ms"]
            candidate=times["head"]["median_decode_step_ms"]
            drift=abs(before-after)/before
            gain=min(before,after)/candidate
            meta["executor_timing_gate"]=dict(reference_drift=drift,min_speedup=gain,
                passed=math.isfinite(gain) and drift<=.05 and gain>1.02)
        meta["complete"]=True
    except Exception as e:
        meta["error"]=repr(e)
        raise
    finally:
        if model is not None and hasattr(model,"w4a8_mode"):
            activate_w4a8(model,"off")
        persist()
        print("W4A8 MODEL QUALIFIED",meta["qualified"],flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("model-path","baseline-dir","paired-proof","tuned-proof","native-proof",
                 "reuse-proof","recheck-proof","output-dir"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--group-size",type=int,choices=(16,32,64),default=64)
    p.add_argument("--calibrated",action="store_true",help="GPTQ-style full Hessian W8A8-target PTQ")
    p.add_argument("--calibration-row-chunk",type=int,default=8192)
    p.add_argument("--g32-proof",type=Path,help="Full-power native G32 tuning evidence (opt-in)")
    p.add_argument("--covariance-mix",type=float,default=1.0,
                   help="Activation covariance weight in balanced Hessian objective")
    a=p.parse_args()
    if sys.platform!="linux" or a.output_dir.exists() or not 1<=a.calibration_row_chunk<=32768 or (a.calibrated and a.group_size not in (32,64)) or (a.g32_proof is not None and a.group_size!=32) or not 0<=a.covariance_mix<=1 or (a.covariance_mix!=1 and not a.calibrated):
        p.error("Linux and fresh output directory required")
    configure_linux_threading()
    a.model_path=a.model_path.resolve(strict=True)
    manifest,prior,_=baseline(a.baseline_dir,a.model_path)
    proof,tuned,native,reuse,recheck=[load(folder/"summary.json") for folder in (
        a.paired_proof,a.tuned_proof,a.native_proof,a.reuse_proof,a.recheck_proof)]
    if (not qualified_proof(proof,manifest,a.model_path) or not tuned.get("complete")
            or not tuned.get("qualified") or tuned.get("model")!=str(a.model_path)
            or tuned.get("workload_sha256")!=digest(manifest) or tuned.get("runtime")!=proof["runtime"]
            or set(tuned.get("results",{}))!={str(b) for b in WIDTHS}
            or not all(logit_gate(r,"paired") for r in tuned["results"].values())
            or not nll_gate(tuned["nll"]["reference"],tuned["nll"]["tuned"],"paired")
            or not all(matches(q,proof,manifest,a.model_path) for q in (native,reuse,recheck))
            or not measurement(native,"head",1) or not measurement(native,"head",16)
            or not measurement(reuse,"gate_up",32) or not measurement(reuse,"head",32,strict=False)):
        p.error("Require matching qualified reference and native kernel evidence")
    commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    g32=load(a.g32_proof/"summary.json") if a.g32_proof is not None else None
    if g32 is not None and (not matches(g32,proof,manifest,a.model_path)
            or not all(measurement_g32(g32,m) for m in G32_TILES)):
        p.error("Require matching repeat-qualified G32 native kernel proof")
    for q in (proof,tuned,native,reuse,recheck,*([g32] if g32 is not None else [])):
        subprocess.check_call(["git","merge-base","--is-ancestor",q["commit"],commit],cwd=ROOT)
    parity(a,manifest,prior,proof,tuned,native,reuse,recheck,commit,g32=g32)


if __name__=="__main__":
    main()
