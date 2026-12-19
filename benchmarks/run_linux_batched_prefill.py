"""Same-history and serving ablation of batched cold prefill reference/Flash."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from benchmarks.benchmark_cross_engine import digest, save
from benchmarks.run_linux_attention_ablation import summarize
from benchmarks.run_linux_batch_numerics import select_trial, run_layout, quality_summary
from benchmarks.run_linux_fp16_comparison import ROOT, PORT, configure_linux_threading, iso_serve, run_engine
from benchmarks.run_linux_scheduler_budget import checkpoint_writer, measure_deltas
from benchmarks.run_sglang_comparison import baseline, load, validate_report

PROFILES = dict(reference_before="off", batched_reference="reference",
                batched_flash="flash", reference_after="off")


def overrides(name):
    return dict(ISOCLINE_INFER_NATIVE_PAGED_ATTENTION="0",
                ISOCLINE_INFER_PREFILL_ATTENTION="reference",
                ISOCLINE_INFER_PACKED_BATCH_METADATA="1",
                ISOCLINE_INFER_FUSED_GRAPH_METADATA="0",
                ISOCLINE_INFER_PACKED_QKV="0",
                ISOCLINE_INFER_BATCH_PREFILL=PROFILES[name])


def command(name,model,port):
    return [sys.executable,"-u","-m","benchmarks.run_linux_batched_prefill",
            "--serve-profile",name,"--model-path",str(model),"--port",str(port)]


def active(mode, counts):
    if mode=="off":
        return not counts
    groups=counts.get("groups",0)
    return (groups>0 and counts.get("segments",0)>=2*groups and counts.get("tokens",0)>0
            and counts.get(mode+"_groups",0)==groups and not counts.get("flash_unsupported",0))


def numerical_gate(report,mode,counts):
    return (active(mode,counts) and report["max_relative_rmse"]<=0.01
            and report["min_cosine"]>=0.9999 and report["top1_mismatches"]<=5
            and (report["max_reference_margin_on_mismatch"] or 0)<=0.05)


def verify_activation(name,metrics):
    s=metrics["scheduler"]
    b=s["kv"].get("packed_batch_metadata")
    if not b or b["builds"]!=s["iterations"] or b["int64_values"]<=0:
        raise ValueError("Packed metadata must be active on all profiles")
    g=s["kv"]["decode_graphs"]
    if g["fused_metadata_enabled"] or g["fused_metadata_updates"]:
        raise ValueError("Unexpected fused metadata")
    counts=s["kv"].get("batched_prefill",{})
    if not active(PROFILES[name],counts):
        raise ValueError("Batched prefill activation failed: "+repr(counts))
    return dict(batched_prefill=counts,packed_metadata=b,decode_graphs=g)


def parity(model,manifest,prior,out,commit):
    from run_isocline_infer_v2 import plan,clean_environment
    settings=plan("small-fp16",model_path=model)["environment"]
    settings.update(overrides("reference_before"))
    env=clean_environment(os.environ,settings)
    os.environ.clear()
    os.environ.update(env)
    import torch
    from importlib.metadata import version
    from isocline_infer.models.tokenizer import Tokenizer
    from isocline_infer.models.weight_loader import load_model
    from isocline_infer.kernels.preload import preload_cuda_extensions
    from isocline_infer.models.batched_prefill import reset_stats,stats
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    runtime=dict(torch=str(torch.__version__),cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0),
                 capability=list(torch.cuda.get_device_capability(0)),transformers=version("transformers"))
    if any(runtime[k]!=prior[k] for k in runtime):
        raise ValueError("Use original baseline environment")
    trial=select_trial(manifest,1)
    tok=Tokenizer(model)
    prompts=[list(tok.encode_chat(q["messages"])) for q in trial["requests"]]
    if any(len(ids)!=trial["prompt_tokens"] for ids in prompts):
        raise ValueError("Prompt tokenizer parity failed")
    out.mkdir(parents=True)
    meta=dict(schema=1,model=str(model),runtime=runtime,commit=commit,workload_sha256=digest(manifest),
              prompt_ids_sha256=digest(prompts),case=trial["id"],complete=False,results={},
              scope="fixed 32/32 teacher-forced, not general semantic quality")
    try:
        m=load_model(model,weight_quantization="fp16").eval()
        preload_cuda_extensions()
        with torch.inference_mode():
            reset_stats()
            teacher,ref,graph=run_layout(torch,m,prompts,trial["cap"],32,32)
            if stats():
                raise ValueError("Reference unexpectedly grouped prefill")
            meta["reference_graph"]=graph
            save(out/"teacher_tokens.json",teacher)
            for name in ("batched_reference","batched_flash"):
                mode=PROFILES[name]
                os.environ["ISOCLINE_INFER_BATCH_PREFILL"]=mode
                reset_stats()
                rows,g=run_layout(torch,m,prompts,trial["cap"],32,32,teacher=teacher,reference=ref)
                report=quality_summary(rows,len(prompts)*trial["cap"])
                counts=stats()
                report["activation"]=counts
                report["graph"]=g
                report["numerical_gate"]=numerical_gate(report,mode,counts)
                meta["results"][name]=report
                save(out/(name+".json"),rows)
                print(json.dumps({k:v for k,v in report.items() if k not in ("graph","mismatch_rows")}),flush=True)
        meta["complete"]=True
    except Exception as exc:
        meta["error"]=repr(exc)
        raise
    finally:
        save(out/"summary.json",meta)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-path",type=Path,required=True)
    p.add_argument("--baseline-dir",type=Path)
    p.add_argument("--output-dir",type=Path)
    p.add_argument("--numerics",action="store_true")
    p.add_argument("--parity-dir",type=Path)
    p.add_argument("--startup-timeout",type=float,default=1200)
    p.add_argument("--cooldown-seconds",type=float,default=15)
    p.add_argument("--port",type=int,default=PORT)
    p.add_argument("--serve-profile",choices=PROFILES,help=argparse.SUPPRESS)
    a=p.parse_args()
    if sys.platform!="linux":
        p.error("Linux only")
    configure_linux_threading()
    if a.serve_profile:
        iso_serve(a.model_path,a.port,attention_overrides=overrides(a.serve_profile),batch_budget=4096)
        return
    if a.baseline_dir is None or a.output_dir is None or a.output_dir.exists() or not (
            1<=a.port<=65535 and a.startup_timeout>0 and a.cooldown_seconds>=0):
        p.error("Use original baseline, fresh output and valid timeouts")
    model=a.model_path.resolve(strict=True)
    manifest,prior,_=baseline(a.baseline_dir,model)
    commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    if a.numerics:
        parity(model,manifest,prior,a.output_dir,commit)
        return
    if a.parity_dir is None:
        p.error("Pass --parity-dir from same-commit numerical run")
    q=load(a.parity_dir/"summary.json")
    if not q["complete"] or q["commit"]!=commit or q["workload_sha256"]!=digest(manifest):
        p.error("Use matching complete numerical run")
    profiles={n:mode for n,mode in PROFILES.items()
              if mode=="off" or q["results"][n]["numerical_gate"]}
    if len(profiles)==2:
        p.error("Neither candidate passed the exploratory numerical gate")
    probe=json.loads(subprocess.check_output([sys.executable,"-c",
        "import json,torch; from importlib.metadata import version; "
        "print(json.dumps(dict(torch=str(torch.__version__),cuda=torch.version.cuda,"
        "gpu=torch.cuda.get_device_name(0),capability=torch.cuda.get_device_capability(0),"
        "transformers=version('transformers'))))"],text=True,timeout=120))
    if any(probe[k]!=prior[k] for k in probe) or probe!=q["runtime"]:
        p.error("Use original baseline environment")
    a.output_dir.mkdir(parents=True)
    save(a.output_dir/"workload.json",manifest)
    meta=dict(schema=1,model=str(model),runtime=probe,workload_sha256=digest(manifest),
              commit=commit,profiles=profiles,excluded_profiles=list(set(PROFILES)-set(profiles)),
              batch_budget=4096,records=[],activation={},wave_metrics={},complete=False)
    reports={}
    try:
        for name in profiles:
            folder=a.output_dir/name
            record=run_engine(name,model,a.port,folder,manifest,a.startup_timeout,
                              launch_command=command(name,model,a.port),
                              checkpoint=checkpoint_writer(a.port,folder/"case_metrics.json"))
            report=load(folder/"report.json")
            validate_report(report,manifest)
            meta["records"].append(record)
            reports[name]=report
            meta["activation"][name]=verify_activation(name,load(folder/"final_server_metrics.json"))
            meta["wave_metrics"][name]=measure_deltas(load(folder/"case_metrics.json"),report)
            save(a.output_dir/"summary.json",meta)
            time.sleep(a.cooldown_seconds)
        meta["comparison"]=summarize(reports,meta["records"],profiles=profiles)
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
