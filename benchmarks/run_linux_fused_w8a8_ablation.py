"""Exact same-quantization parity and bracketed HTTP test of fused gate/up."""
import argparse
import gc
from importlib.metadata import version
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
from benchmarks.run_linux_w8a8_ablation import overrides as smooth_overrides
from benchmarks.profile_linux_smooth_w8a8 import load_profile_model
from benchmarks.run_sglang_comparison import baseline,load,validate_report
from isocline_infer.models.w8a8_policy import FUSED_GATE_UP_TILES

PROFILES=dict(reference_before=False,fused=True,reference_after=False)
WIDTHS=(1,4,16,32)
FLAG="ISOCLINE_INFER_W8A8_FUSED_GATE_UP"


def overrides(profile):
    return dict(smooth_overrides("smooth_combined"), **{FLAG:str(int(PROFILES[profile]))})


def activation(counts, fused, *, required_shapes=()):
    regular={"head_calls","gate_up_calls","down_calls"}
    if not all(type(counts.get(k)) is int and counts[k]>0 for k in regular):
        return False
    total=counts.get("fused_gate_up_calls",0)
    legal={f"fused_gate_up_m{m}_calls" for m in FUSED_GATE_UP_TILES}
    keys=set(counts)-regular-{"fused_gate_up_calls"}
    if not keys<=legal or any(type(counts[k]) is not int or counts[k]<=0 for k in keys):
        return False
    if type(total) is not int or total!=sum(counts[k] for k in keys) or total>counts["gate_up_calls"]:
        return False
    if not fused:
        return total==0
    return total>0 and all(f"fused_gate_up_m{m}_calls" in keys for m in required_shapes)


def parity_gate(report,expected):
    return (report["checkpoints"]==expected and report["exact_logit_rows"]==expected
            and report["max_abs_error"]==0 and report["top1_mismatches"]==0)


def runtime_probe():
    import torch
    return dict(torch=str(torch.__version__),cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0),
                capability=list(torch.cuda.get_device_capability(0)),transformers=version("transformers"))


def parity(model_path,manifest,prior,out,commit,previous):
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
    from isocline_infer.models.w8a8_model import reset_stats,stats
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    runtime=runtime_probe()
    if any(runtime[k]!=prior[k] for k in runtime) or runtime!=previous["runtime"]:
        raise ValueError("Use original baseline environment")
    if (not previous.get("complete") or not previous.get("smooth") or
            previous["workload_sha256"]!=digest(manifest) or
            not previous["results"]["smooth_combined"]["numerical_gate"]):
        raise ValueError("Use previous validated smoothing numerics")
    trial=select_trial(manifest,1)
    tok=Tokenizer(model_path)
    prompts=[list(tok.encode_chat(q["messages"])) for q in trial["requests"]]
    if any(len(ids)!=128 for ids in prompts) or digest(prompts)!=previous["prompt_ids_sha256"]:
        raise ValueError("Prompt tokenizer parity failed")
    out.mkdir(parents=True)
    meta=dict(schema=1,model=str(model_path),runtime=runtime,commit=commit,
              workload_sha256=digest(manifest),prompt_ids_sha256=digest(prompts),
              scope="exact fused vs separate smooth W8A8, same histories and batch shapes",
              complete=False,all_exact=False,results={})
    save(out/"summary.json",meta)
    try:
        model=load_profile_model(torch,load_model,model_path)
        if model.w8a8_mode!="smooth_combined":
            raise ValueError("Expected smooth combined weights")
        expected=previous["results"]["smooth_combined"]["calibration"]
        actual=model.w8a8_calibration
        keys=("calibration_sha256","alpha","projections","tokens")
        if any(actual[k]!=expected[k] for k in keys):
            raise ValueError("Calibration mismatch")
        meta["calibration"]=actual
        modules=[layer.mlp.w8a8_gate_up for layer in model.model.layers]
        if len(modules)!=24 or any(m.fused for m in modules):
            raise ValueError("Expected 24 unfused W8A8 gate/up modules")
        preload_cuda_extensions()
        # Each run_layout owns and destroys its executor/graphs. Reuse the
        # identical frozen weights; change the experimental Python dispatch
        # only after the old graph has been destroyed.
        for width in WIDTHS:
            print(f"=== EXACT FUSED PARITY C{width} ===",flush=True)
            for m in modules: m.fused=False
            reset_stats()
            with torch.inference_mode():
                teacher,ref,g0=run_layout(torch,model,prompts,32,width,width)
            c0=stats()
            if not activation(c0,False):
                raise ValueError("Unfused reference activation mismatch")
            for m in modules: m.fused=True
            reset_stats()
            with torch.inference_mode():
                rows,g1=run_layout(torch,model,prompts,32,width,width,teacher=teacher,reference=ref)
            c1=stats()
            required={width,width*128}&set(FUSED_GATE_UP_TILES)
            if not activation(c1,True,required_shapes=required):
                raise ValueError(f"Fused activation mismatch C{width}: {c1}")
            result=quality_summary(rows,1024)
            result.update(exact=parity_gate(result,1024),reference_activation=c0,
                          candidate_activation=c1,reference_graph=g0,candidate_graph=g1)
            meta["results"][str(width)]=result
            save(out/f"rows_c{width}.json",rows)
            save(out/"summary.json",meta)
            print(json.dumps({k:v for k,v in result.items() if k!="mismatch_rows"}),flush=True)
            del ref,teacher,rows
            gc.collect()
        meta["all_exact"]=all(r["exact"] for r in meta["results"].values())
        meta["complete"]=True
    except Exception as exc:
        meta["error"]=repr(exc)
        raise
    finally:
        save(out/"summary.json",meta)
    if not meta["all_exact"]:
        raise SystemExit("Exact parity failed; do not benchmark serving")


def verify_serving(name,metrics):
    s=metrics["scheduler"]
    kv=s["kv"]
    b=kv.get("packed_batch_metadata")
    if not b or b["builds"]!=s["iterations"] or b["int64_values"]<=0:
        raise ValueError("Expected optimized packed batch metadata")
    g=kv["decode_graphs"]
    if g["fused_metadata_enabled"] or g["fused_metadata_updates"]:
        raise ValueError("Unexpected fused graph metadata")
    state=kv["w8a8"]
    if state["mode"]!="smooth_combined" or not activation(state["host_calls"],PROFILES[name],
                                                       required_shapes=(32,) if PROFILES[name] else ()):
        raise ValueError(f"Unexpected W8A8 activation {state}")
    return state


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-path",type=Path,required=True)
    p.add_argument("--baseline-dir",type=Path)
    p.add_argument("--output-dir",type=Path)
    p.add_argument("--original-numerics",type=Path)
    p.add_argument("--numerics",action="store_true")
    p.add_argument("--parity-dir",type=Path)
    p.add_argument("--port",type=int,default=PORT)
    p.add_argument("--startup-timeout",type=float,default=1200)
    p.add_argument("--cooldown-seconds",type=float,default=15)
    p.add_argument("--serve-profile",choices=PROFILES,help=argparse.SUPPRESS)
    a=p.parse_args()
    configure_linux_threading()
    if sys.platform!="linux": p.error("Linux only")
    if a.serve_profile:
        iso_serve(a.model_path,a.port,attention_overrides=overrides(a.serve_profile),batch_budget=4096)
        return
    if (a.baseline_dir is None or a.output_dir is None or a.output_dir.exists() or
            not 1<=a.port<=65535 or a.startup_timeout<=0 or a.cooldown_seconds<0):
        p.error("Require original baseline and fresh output directory")
    model=a.model_path.resolve(strict=True)
    manifest,prior,_=baseline(a.baseline_dir,model)
    commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    if a.numerics:
        if a.original_numerics is None: p.error("Require validated smoothing numerics")
        parity(model,manifest,prior,a.output_dir,commit,load(a.original_numerics/"summary.json"))
        return
    if a.parity_dir is None: p.error("Require exact same-commit parity")
    q=load(a.parity_dir/"summary.json")
    if (not q["complete"] or not q["all_exact"] or q["commit"]!=commit or
            q["workload_sha256"]!=digest(manifest) or set(q["results"])!={str(w) for w in WIDTHS} or
            not all(parity_gate(r,1024) for r in q["results"].values())):
        p.error("Exact parity required before serving")
    probe=json.loads(subprocess.check_output([sys.executable,"-c",
        "import json; from benchmarks.run_linux_fused_w8a8_ablation import runtime_probe; print(json.dumps(runtime_probe()))"],
        text=True,timeout=120))
    if probe!=q["runtime"] or any(probe[k]!=prior[k] for k in probe): p.error("Runtime mismatch")
    a.output_dir.mkdir(parents=True)
    save(a.output_dir/"workload.json",manifest)
    meta=dict(schema=1,model=str(model),runtime=probe,commit=commit,workload_sha256=digest(manifest),
              profiles=PROFILES,batch_budget=4096,records=[],activation={},wave_metrics={},complete=False)
    reports={}
    try:
        for name in PROFILES:
            folder=a.output_dir/name
            cmd=[sys.executable,"-u","-m","benchmarks.run_linux_fused_w8a8_ablation",
                 "--serve-profile",name,"--model-path",str(model),"--port",str(a.port)]
            record=run_engine(name,model,a.port,folder,manifest,a.startup_timeout,launch_command=cmd,
                              checkpoint=checkpoint_writer(a.port,folder/"case_metrics.json"))
            meta["records"].append(record)
            reports[name]=load(folder/"report.json")
            validate_report(reports[name],manifest)
            meta["activation"][name]=verify_serving(name,load(folder/"final_server_metrics.json"))
            marker="[Isocline Infer] W8A8 calibration: "
            lines=(folder/"server.log").read_text(errors="replace").splitlines()
            records=[json.loads(line.split(marker,1)[1]) for line in lines if marker in line]
            expected=q["calibration"]
            if len(records)!=1 or any(records[0][k]!=expected[k] for k in
                    ("calibration_sha256","alpha","projections","tokens")):
                raise ValueError("Serving calibration differs from exact parity")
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
    if not meta["all_fixed_budget"]:
        raise SystemExit("Fixed-budget qualification failed")


if __name__=="__main__":
    main()
