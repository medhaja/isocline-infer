"""Full-model qualification of fast small-gate Triton + native W8A8 down.

No defaults change, and no INT4 mixed-mask stacking until these placements
pass quality and timings. New W8 placements are NOT exact to FP16.
"""
import argparse
import gc
import math
import os
from pathlib import Path
import subprocess
import sys

from benchmarks.benchmark_cross_engine import digest,save
from benchmarks.run_linux_batch_numerics import run_layout,select_trial,quality_summary
from benchmarks.run_linux_fp16_comparison import ROOT,configure_linux_threading
from benchmarks.run_linux_fused_w8a8_ablation import runtime_probe,activation as regular_activation
from benchmarks.run_linux_paired_decode_ablation import overrides,activated,logit_gate,nll_gate,WIDTHS
from benchmarks.run_linux_idle_coalesce import qualified_proof
from benchmarks.run_linux_native_w4a8_model import matches,candidate_nll,CAL_KEYS
from benchmarks.run_linux_g32_mlp_model import nll,timings,timing_gate
from benchmarks.run_linux_value_attention import heldout_windows
from benchmarks.profile_linux_smooth_w8a8 import load_profile_model
from benchmarks.run_sglang_comparison import baseline,load
from benchmarks.run_paired_kv_gather import paired_summary
from isocline_infer.models.w8a8_decode_policy import SMALL_GATE,NATIVE_DOWN,GEOMETRY,expected_calls


def control_gain(s,control):
    fp=[s["fp16_"+d]["median_ms"] for d in ("before","after")]
    got=[s[control+"_"+d]["median_ms"] for d in ("before","after")]
    if not all(math.isfinite(v) and v>0 for v in (*fp,*got)):
        raise ValueError("Invalid control timing")
    return (min(fp)/max(got),abs(fp[0]-fp[1])/fp[0]<=.10 and abs(got[0]-got[1])/got[0]<=.10)


def proof_case(q,kind,m):
    r=q.get("results",{}).get(f"{kind}:{m}",{})
    if (q.get("complete") is not True or r.get("kind")!=kind or r.get("M")!=m
            or (r.get("K"),r.get("N"))!=GEOMETRY[kind] or r.get("active_control")!="fp16"
            or len(r.get("sweeps",[]))!=2):
        return False
    try:
        for sweep in r["sweeps"]:
            if kind=="gate_up":
                # The original benchmark explicitly checks both W8 reference
                # tiles agree, and verifies each native candidate against the
                # primary reference AND the independently sampled oracle.
                if tuple(r["reference_tiles"][1])!=SMALL_GATE[m] or not any(
                    v.get("status")=="ok" and v.get("exact_panels")==[True,True] and v.get("exact_oracle")==[True,True]
                    for v in sweep["candidates"].values()):
                    return False
                gain,stable=control_gain(sweep,"w8_extra")
                if not stable or gain<=1.05:
                    return False
            else:
                variant=NATIVE_DOWN[m]
                e,w,mt,s=variant
                row=sweep["candidates"][f"{e}_w{w}_m{mt}_s{s}"]
                if (row.get("status")!="ok" or tuple(row["variant"])!=variant
                        or row.get("exact_panels")!=[True,True] or row.get("exact_oracle")!=[True,True]):
                    return False
                for c in ("fp16","w8","w8_extra"):
                    cmp=paired_summary(sweep[c+"_before"],sweep[c+"_after"],row["timing"])
                    if not cmp["stable"] or not math.isfinite(cmp["speedup"]) or cmp["speedup"]<=1.05:
                        return False
    except (KeyError,TypeError,ValueError,IndexError,ZeroDivisionError):
        return False
    return True


def check_calls(state,mode,b):
    expected=expected_calls(mode,b)
    layers=state.get("layers",{})
    return (state.get("mode")==mode and set(layers)=={str(i) for i in range(24)}
            and all(set(c)==expected and all(type(v) is int and v>0 for v in c.values())
                    for c in layers.values()))


def quality(r,mode,b):
    if not expected_calls(mode,b):
        return logit_gate(r,"paired")
    return (r["checkpoints"]==1024 and all(math.isfinite(r[k]) for k in ("max_relative_rmse","min_cosine"))
            and r["max_relative_rmse"]<=.15 and r["min_cosine"]>=.99 and r["top1_mismatches"]<=.15*1024)


def run(a,manifest,prior,proof,tuned,native,commit):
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
    a.output_dir.mkdir(parents=True)
    meta=dict(schema=1,complete=False,model=str(a.model_path),runtime=runtime,commit=commit,
        scope="new W8A8 decode placements: fixed histories, 992 actual-token labels, warm executor; not HTTP",
        workload_sha256=digest(manifest),prompt_ids_sha256=digest(prompts),heldout_sha256=digest(heldout),
        calibration=proof["calibration"],source_commits={k:v["commit"] for k,v in
             (("paired",proof),("tuned",tuned),("native",native))},
        dispatch=dict(gate=SMALL_GATE,down=NATIVE_DOWN),results={},nll={},timings={},qualified={})
    def persist(): save(a.output_dir/"summary.json",meta)
    persist()
    model=None
    try:
        model=load_profile_model(torch,load_model,a.model_path)
        if any(model.w8a8_calibration[k]!=proof["calibration"][k] for k in CAL_KEYS):
            raise ValueError("Calibration mismatch")
        preload_cuda_extensions()
        keys=set(model.state_dict())
        before=torch.cuda.memory_allocated()
        added=prepare(model)
        if set(model.state_dict())!=keys:
            raise RuntimeError("Checkpoint keys changed")
        meta.update(additional_bytes=added,allocated_delta=torch.cuda.memory_allocated()-before)
        persist()
        def choose(mode):
            activate(model,mode)
            reset_paired()
            reset_w8()
        def check(mode,b):
            s,p,w,t=stats(model),paired_stats(),w8_stats(),tuned_stats()
            if not check_calls(s,mode,b) or not activated(p,"paired",(f"{b}x256",)) or not regular_activation(w,False) or not t["enabled"]:
                raise RuntimeError(f"Backend mismatch: {s}, {p}, {w}, {t}")
            return dict(native=s,paired=p,w8=w,tuned=t)
        for b in WIDTHS:
            key=str(b)
            print("=== W8 DECODE C",b,"===",flush=True)
            meta["results"][key]={}
            meta["nll"][key]={}
            meta["timings"][key]={}
            meta["qualified"][key]=[]
            choose("off")
            with torch.inference_mode():
                teacher,ref,g0=run_layout(torch,model,prompts,32,b,b)
            a0=check("off",b)
            modes=("gate","down","both") if b in SMALL_GATE else ("down",)
            for mode in modes:
                choose(mode)
                with torch.inference_mode():
                    rows,g1=run_layout(torch,model,prompts,32,b,b,teacher=teacher,reference=ref)
                r=quality_summary(rows,1024)
                r.update(passed=quality(r,mode,b),reference_activation=a0,candidate_activation=check(mode,b),
                         reference_graph=g0,candidate_graph=g1)
                meta["results"][key][mode]=r
                save(a.output_dir/f"c{b}_{mode}_rows.json",rows)
                persist()
                print("QUALITY",b,mode,r["passed"],r["max_relative_rmse"],r["min_cosine"],r["top1_mismatches"],flush=True)
                del rows
            del ref
            gc.collect()
            candidates=[m for m,r in meta["results"][key].items() if r["passed"]]
            if not candidates:
                continue
            for mode in ("off",*candidates):
                choose(mode)
                with torch.inference_mode():
                    r=nll(torch,model,heldout,b)
                r["activation"]=check(mode,b)
                if mode!="off":
                    r["delta_nll"]=r["nll"]-meta["nll"][key]["off"]["nll"]
                    r["passed"]=candidate_nll(meta["nll"][key]["off"],r)
                meta["nll"][key][mode]=r
                persist()
                print("NLL",b,mode,r["nll"],r.get("delta_nll"),flush=True)
            candidates=[m for m in candidates if meta["nll"][key][m]["passed"]]
            if not candidates:
                continue
            sweeps=[]
            meta["timings"][key]=sweeps
            for order in (candidates,list(reversed(candidates))):
                t={}
                sweeps.append(t)
                for label in ("reference_before",*order,"reference_after"):
                    mode="off" if label.startswith("reference_") else label
                    choose(mode)
                    with torch.inference_mode():
                        r=timings(torch,model,prompts,teacher,b)
                    r["activation"]=check(mode,b)
                    t[label]=r
                    persist()
                    print("TIMING",b,label,r["median_step_tokens_per_second"],flush=True)
                for mode in candidates:
                    t[mode]["gate"]=timing_gate(t["reference_before"]["median_decode_step_ms"],
                       t["reference_after"]["median_decode_step_ms"],t[mode]["median_decode_step_ms"])
                persist()
            meta["qualified"][key]=[m for m in candidates if all(t[m]["gate"]["passed"] for t in sweeps)]
            persist()
        meta["complete"]=True
    except Exception as e:
        meta["error"]=repr(e)
        raise
    finally:
        if model is not None and hasattr(model,"w8a8_decode_mode"):
            activate(model,"off")
        persist()
        print("W8 DECODE QUALIFIED",meta["qualified"],flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("model-path","baseline-dir","paired-proof","tuned-proof","native-proof","output-dir"):
        p.add_argument("--"+name,type=Path,required=True)
    a=p.parse_args()
    if sys.platform!="linux" or a.output_dir.exists():
        p.error("Linux and fresh output required")
    configure_linux_threading()
    a.model_path=a.model_path.resolve(strict=True)
    manifest,prior,_=baseline(a.baseline_dir,a.model_path)
    proof,tuned,native=[load(f/"summary.json") for f in (a.paired_proof,a.tuned_proof,a.native_proof)]
    if (not qualified_proof(proof,manifest,a.model_path) or not tuned.get("complete") or not tuned.get("qualified")
            or tuned.get("model")!=str(a.model_path) or tuned.get("runtime")!=proof["runtime"]
            or tuned.get("workload_sha256")!=digest(manifest)
            or set(tuned.get("results",{}))!={str(b) for b in WIDTHS}
            or not all(logit_gate(r,"paired") for r in tuned["results"].values())
            or not nll_gate(tuned["nll"]["reference"],tuned["nll"]["tuned"],"paired")
            or not matches(native,proof,manifest,a.model_path) or native.get("layer")!=12
            or not all(proof_case(native,"gate_up",m) for m in SMALL_GATE)
            or not all(proof_case(native,"down",m) for m in NATIVE_DOWN)):
        p.error("Require repeat-qualified W8A8 evidence on matching workload and runtime")
    commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    for q in (proof,tuned,native):
        subprocess.check_call(["git","merge-base","--is-ancestor",q["commit"],commit],cwd=ROOT)
    run(a,manifest,prior,proof,tuned,native,commit)


if __name__=="__main__":
    main()
