"""Exact qualification of the four real-GEMM tuning winners.

Same paired attention, smoothed W8A8 weights, graph and scheduler settings.
Only opt-in GEMM tile selection changes. No approximate INT8 backend.
"""
import argparse
import gc
import math
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from benchmarks.benchmark_cross_engine import digest,save
from benchmarks.run_linux_attention_ablation import summarize
from benchmarks.run_linux_batch_numerics import select_trial,run_layout,quality_summary
from benchmarks.run_linux_fp16_comparison import ROOT,PORT,configure_linux_threading,iso_serve,run_engine
from benchmarks.run_linux_scheduler_budget import checkpoint_writer,measure_deltas
from benchmarks.run_linux_fused_w8a8_ablation import runtime_probe,activation as w8a8_activation
from benchmarks.run_linux_paired_decode_ablation import (
    overrides as paired_overrides,activated,logit_gate,nll_gate,actual_decode_nll,
    phase_timings,verify_serving,WIDTHS,
)
from benchmarks.run_linux_idle_coalesce import qualified_proof
from benchmarks.run_linux_value_attention import heldout_windows
from benchmarks.run_paired_kv_gather import paired_summary
from benchmarks.run_real_w8a8_gemm import candidate_name
from benchmarks.profile_linux_smooth_w8a8 import load_profile_model
from benchmarks.run_sglang_comparison import baseline,load,validate_report
from isocline_infer.models.w8a8_policy import (TUNED_GEMM_FLAG as FLAG,
    TUNED_GEMM_TILES,TUNED_GEMM_GEOMETRY,select_tile)

PROFILES=dict(reference_before=False,tuned=True,reference_after=False)
KEYS={f"{kind}:{m}" for kind,m in TUNED_GEMM_TILES}
REQUIRED={1:("head:1",),4:(),16:("head:16",),32:("head:32","gate_up:32")}


def overrides(profile):
    return dict(paired_overrides("paired"),**{FLAG:str(int(PROFILES[profile])),
                 "ISOCLINE_INFER_IDLE_COALESCE_MS":"0"})


def tuning_proof(q,proof,manifest,model):
    if (q.get("complete") is not True or q.get("model")!=str(model)
            or q.get("runtime")!=proof["runtime"] or q.get("workload_sha256")!=digest(manifest)
            or q.get("prompt_sha256",[None])[0]!=proof["prompt_ids_sha256"]
            or any(q.get("calibration",{}).get(k)!=proof["calibration"][k] for k in
                   ("calibration_sha256","alpha","projections","tokens"))):
        return False
    for (kind,m),tile in TUNED_GEMM_TILES.items():
        r=q.get("results",{}).get(f"{kind}:{m}",{})
        if (r.get("kind")!=kind or r.get("M")!=m or (r.get("K"),r.get("N"))!=TUNED_GEMM_GEOMETRY[kind]
                or tuple(r.get("reference_tile",()))!=select_tile(kind,m) or len(r.get("sweeps",[]))!=2):
            return False
        for s in r["sweeps"]:
            v=s["candidates"].get(candidate_name(tile),{})
            if (v.get("status")!="ok" or v.get("bitwise_exact") is not True
                    or v.get("exact_panels")!=[True,True] or v.get("int8_mma_ptx") is not True
                    or tuple(v.get("tile",()))!=tile):
                return False
            c=paired_summary(s["reference_before"],s["reference_after"],v["timing"])
            if not c["stable"] or not math.isfinite(c["speedup"]) or c["speedup"]<=1.05:
                return False
    return True


def tune_activation(state,regular,enabled,required=(),*,exact_shapes=False):
    counts=state.get("calls_by_shape")
    if (state.get("enabled") is not enabled or type(state.get("host_calls")) is not int
            or not isinstance(counts,dict) or not set(counts)<=KEYS
            or any(type(v) is not int or v<=0 for v in counts.values())
            or sum(counts.values())!=state["host_calls"]):
        return False
    if not enabled: return not counts
    if not set(required)<=set(counts) or (exact_shapes and set(required)!=set(counts)): return False
    for kind in ("head","gate_up"):
        if sum(v for k,v in counts.items() if k.startswith(kind+":"))>regular.get(kind+"_calls",0):
            return False
    return True


def parity(model_path,manifest,prior,out,commit,proof,tuning):
    from run_isocline_infer_v2 import plan,clean_environment
    settings=plan("small-fp16",model_path=model_path)["environment"]
    settings.update(overrides("reference_before"))
    env=clean_environment(os.environ,settings)
    os.environ.clear()
    os.environ.update(env)
    import torch
    from isocline_infer.models.tokenizer import Tokenizer
    from isocline_infer.models.weight_loader import load_model
    from isocline_infer.kernels.preload import preload_cuda_extensions
    from isocline_infer.models.experimental_decode import reset_stats,stats
    from isocline_infer.models.w8a8_model import reset_stats as reset_w8a8,stats as w8a8_stats,tuned_stats
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    runtime=runtime_probe()
    if runtime!=proof["runtime"] or any(runtime[k]!=prior[k] for k in runtime):
        raise ValueError("Runtime mismatch")
    tok=Tokenizer(model_path)
    prompts=[list(tok.encode_chat(q["messages"])) for q in select_trial(manifest,1)["requests"]]
    if any(len(p)!=128 for p in prompts) or digest(prompts)!=proof["prompt_ids_sha256"]:
        raise ValueError("Prompt mismatch")
    heldout=heldout_windows(tok)
    out.mkdir(parents=True)
    meta=dict(schema=1,model=str(model_path),runtime=runtime,commit=commit,
              tuning_commit=tuning["commit"],workload_sha256=digest(manifest),
              prompt_ids_sha256=digest(prompts),heldout_sha256=digest(heldout),
              scope="exact tuned vs untuned paired smooth W8A8; 4096 fixed logits and 992 actual-token NLL",
              complete=False,qualified=False,results={},nll={},phase_timings={})
    save(out/"summary.json",meta)
    def activate(enabled):
        os.environ[FLAG]=str(int(enabled))
        reset_stats()
        reset_w8a8()
    def check(enabled,b):
        regular=w8a8_stats()
        tuned=tuned_stats()
        if (not activated(stats(),"paired",(f"{b}x256",)) or not w8a8_activation(regular,False)
                or not tune_activation(tuned,regular,enabled,REQUIRED[b] if enabled else (),exact_shapes=True)):
            raise RuntimeError(f"Wrong backend: paired={stats()}, regular={regular}, tuned={tuned}")
        return dict(regular=regular,tuned=tuned,paired=stats())
    try:
        model=load_profile_model(torch,load_model,model_path)
        if model.w8a8_mode!="smooth_combined" or any(l.mlp.w8a8_gate_up.fused for l in model.model.layers):
            raise ValueError("Expected unfused smooth W8A8")
        actual=model.w8a8_calibration
        if any(actual[k]!=proof["calibration"][k] for k in ("calibration_sha256","alpha","projections","tokens")):
            raise ValueError("Calibration mismatch")
        meta["calibration"]=actual
        preload_cuda_extensions()
        for b in WIDTHS:
            print(f"=== FIXED-HISTORY C{b} ===",flush=True)
            activate(False)
            with torch.inference_mode():
                teacher,ref,g0=run_layout(torch,model,prompts,32,b,b)
            a0=check(False,b)
            activate(True)
            with torch.inference_mode():
                rows,g1=run_layout(torch,model,prompts,32,b,b,teacher=teacher,reference=ref)
            a1=check(True,b)
            r=quality_summary(rows,1024)
            r.update(exact=logit_gate(r,"paired"),reference_activation=a0,candidate_activation=a1,
                     reference_graph=g0,candidate_graph=g1)
            meta["results"][str(b)]=r
            save(out/f"rows_c{b}.json",rows)
            save(out/"summary.json",meta)
            print(json.dumps({k:v for k,v in r.items() if k!="mismatch_rows"}),flush=True)
            del ref,rows
            gc.collect()
        for name,enabled in (("reference",False),("tuned",True)):
            activate(enabled)
            with torch.inference_mode():
                r=actual_decode_nll(torch,model,heldout,prefix=128)
            r["activation"]=check(enabled,32)
            meta["nll"][name]=r
            save(out/"summary.json",meta)
            print("ACTUAL NLL",name,json.dumps(r),flush=True)
        meta["qualified"]=(all(r["exact"] for r in meta["results"].values())
                           and nll_gate(meta["nll"]["reference"],meta["nll"]["tuned"],"paired"))
        if meta["qualified"]:
            for name,enabled in PROFILES.items():
                activate(enabled)
                with torch.inference_mode():
                    r=phase_timings(torch,model,prompts,teacher)
                r["activation"]=check(enabled,32)
                meta["phase_timings"][name]=r
                save(out/"summary.json",meta)
        meta["complete"]=True
    except Exception as exc:
        meta["error"]=repr(exc)
        raise
    finally:
        os.environ[FLAG]="0"
        save(out/"summary.json",meta)
        print("TUNED GEMM QUALITY QUALIFIED",meta["qualified"],flush=True)


def same_commit_parity(q,commit,model,manifest,tuning):
    if (q.get("complete") is not True or q.get("qualified") is not True or q.get("commit")!=commit
            or q.get("model")!=str(model) or q.get("tuning_commit")!=tuning["commit"]
            or q.get("workload_sha256")!=digest(manifest)
            or set(q.get("results",{}))!={str(b) for b in WIDTHS}):
        return False
    def valid(a,enabled,b):
        return (activated(a["paired"],"paired",(f"{b}x256",)) and w8a8_activation(a["regular"],False)
                and tune_activation(a["tuned"],a["regular"],enabled,REQUIRED[b] if enabled else (),exact_shapes=True))
    for b,r in q["results"].items():
        if (not logit_gate(r,"paired") or not valid(r["reference_activation"],False,int(b))
                or not valid(r["candidate_activation"],True,int(b))):
            return False
    return (nll_gate(q["nll"]["reference"],q["nll"]["tuned"],"paired")
            and valid(q["nll"]["reference"]["activation"],False,32)
            and valid(q["nll"]["tuned"]["activation"],True,32))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-path",type=Path,required=True)
    p.add_argument("--baseline-dir",type=Path)
    p.add_argument("--paired-proof",type=Path)
    p.add_argument("--tuning-dir",type=Path)
    p.add_argument("--output-dir",type=Path)
    p.add_argument("--numerics",action="store_true")
    p.add_argument("--parity-dir",type=Path)
    p.add_argument("--port",type=int,default=PORT)
    p.add_argument("--startup-timeout",type=float,default=1200)
    p.add_argument("--cooldown-seconds",type=float,default=20)
    p.add_argument("--serve-profile",choices=PROFILES,help=argparse.SUPPRESS)
    a=p.parse_args()
    if sys.platform!="linux": p.error("Linux only")
    configure_linux_threading()
    if a.serve_profile:
        iso_serve(a.model_path,a.port,attention_overrides=overrides(a.serve_profile),batch_budget=4096)
        return
    if (a.baseline_dir is None or a.paired_proof is None or a.tuning_dir is None
            or a.output_dir is None or a.output_dir.exists() or not 1<=a.port<=65535
            or not math.isfinite(a.startup_timeout) or a.startup_timeout<=0
            or not math.isfinite(a.cooldown_seconds) or a.cooldown_seconds<0):
        p.error("Require baseline, paired and tile tuning proof, fresh output")
    model=a.model_path.resolve(strict=True)
    manifest,prior,_=baseline(a.baseline_dir,model)
    proof=load(a.paired_proof/"summary.json")
    tuning=load(a.tuning_dir/"summary.json")
    if not qualified_proof(proof,manifest,model) or not tuning_proof(tuning,proof,manifest,model):
        p.error("Invalid historical proof for paired attention or tuned tiles")
    commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    for q in (proof,tuning):
        subprocess.check_call(["git","merge-base","--is-ancestor",q["commit"],commit],cwd=ROOT)
    if a.numerics:
        parity(model,manifest,prior,a.output_dir,commit,proof,tuning)
        return
    if a.parity_dir is None: p.error("Require same-commit numerics")
    q=load(a.parity_dir/"summary.json")
    if not same_commit_parity(q,commit,model,manifest,tuning): p.error("Exact tuned quality gate failed")
    probe=json.loads(subprocess.check_output([sys.executable,"-c",
        "import json; from benchmarks.run_linux_fused_w8a8_ablation import runtime_probe; print(json.dumps(runtime_probe()))"],
        text=True,timeout=120))
    if probe!=q["runtime"] or probe!=proof["runtime"]: p.error("Runtime mismatch")
    a.output_dir.mkdir(parents=True)
    save(a.output_dir/"workload.json",manifest)
    meta=dict(schema=1,model=str(model),runtime=probe,commit=commit,workload_sha256=digest(manifest),
              profiles=PROFILES,batch_budget=4096,records=[],activation={},wave_metrics={},complete=False)
    save(a.output_dir/"summary.json",meta)
    reports={}
    try:
        for name,enabled in PROFILES.items():
            folder=a.output_dir/name
            cmd=[sys.executable,"-u","-m","benchmarks.run_linux_tuned_w8a8",
                 "--serve-profile",name,"--model-path",str(model),"--port",str(a.port)]
            rec=run_engine(name,model,a.port,folder,manifest,a.startup_timeout,launch_command=cmd,
                           checkpoint=checkpoint_writer(a.port,folder/"case_metrics.json"))
            meta["records"].append(rec)
            reports[name]=load(folder/"report.json")
            validate_report(reports[name],manifest)
            metrics=load(folder/"final_server_metrics.json")
            paired=verify_serving(name,metrics,selected="paired")
            w=metrics["scheduler"]["kv"]["w8a8"]
            req=("head:1","head:32","gate_up:32") if enabled else ()
            if (not tune_activation(w["tuned_gemm"],w["host_calls"],enabled,req)
                    or metrics["idle_coalesce"]["configured_ms"]!=0):
                raise ValueError("Unexpected tuned GEMM activation")
            meta["activation"][name]=dict(paired=paired,w8a8=w)
            marker="[Isocline Infer] W8A8 calibration: "
            records=[json.loads(line.split(marker,1)[1]) for line in
                     (folder/"server.log").read_text(errors="replace").splitlines() if marker in line]
            if len(records)!=1 or any(records[0][k]!=q["calibration"][k] for k in
                    ("calibration_sha256","alpha","projections","tokens")):
                raise ValueError("Serving calibration mismatch")
            meta["wave_metrics"][name]=measure_deltas(load(folder/"case_metrics.json"),reports[name])
            save(a.output_dir/"summary.json",meta)
            time.sleep(a.cooldown_seconds)
        meta["comparison"]=summarize(reports,meta["records"],profiles=PROFILES)
        meta["all_fixed_budget"]=all(r["fixed_budget_qualified"] for r in meta["comparison"])
        meta["complete"]=True
    except Exception as exc:
        meta["error"]=repr(exc)
        raise
    finally:
        save(a.output_dir/"summary.json",meta)
        print(json.dumps(meta,indent=2),flush=True)
    if not meta["all_fixed_budget"]: raise SystemExit("Fixed-budget qualification failed")


if __name__=="__main__":
    main()
