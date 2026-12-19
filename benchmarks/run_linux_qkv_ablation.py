"""Isolate adaptive packed QKV against the packed-metadata 4096 baseline."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

from benchmarks.benchmark_cross_engine import digest, save
from benchmarks.run_linux_attention_ablation import summarize
from benchmarks.run_linux_fp16_comparison import ROOT, PORT, configure_linux_threading, iso_serve, run_engine
from benchmarks.run_linux_scheduler_budget import checkpoint_writer, measure_deltas
from benchmarks.run_sglang_comparison import baseline, load, validate_report

PROFILES = dict(reference_before=False, packed_qkv=True, reference_after=False)
MARKER = "Packed QKV enabled: 24 layers; rows=1,8,32,512,4096"


def overrides(name):
    return dict(ISOCLINE_INFER_NATIVE_PAGED_ATTENTION="0",
                ISOCLINE_INFER_PREFILL_ATTENTION="reference",
                ISOCLINE_INFER_PACKED_BATCH_METADATA="1",
                ISOCLINE_INFER_FUSED_GRAPH_METADATA="0",
                ISOCLINE_INFER_PACKED_QKV=str(int(PROFILES[name])))


def command(name, model, port):
    if name not in PROFILES:
        raise ValueError(name)
    return [sys.executable,"-u","-m","benchmarks.run_linux_qkv_ablation",
            "--serve-profile",name,"--model-path",str(model),"--port",str(port)]


def verify_activation(name, log, metrics):
    if (log.count(MARKER)==1) != PROFILES[name] or log.count(MARKER)>1:
        raise ValueError("Unexpected packed QKV startup marker")
    s=metrics["scheduler"]
    b=s["kv"].get("packed_batch_metadata")
    if not b or b["builds"]!=s["iterations"] or b["int64_values"]<=0:
        raise ValueError("Packed metadata must be active on both sides")
    graphs=s["kv"]["decode_graphs"]
    if graphs["fused_metadata_enabled"] or graphs["fused_metadata_updates"]:
        raise ValueError("Unexpected fused graph metadata")
    return dict(packed_qkv_initialized=PROFILES[name], packed_metadata=b,
                decode_graphs=graphs)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-path",type=Path,required=True)
    p.add_argument("--baseline-dir",type=Path)
    p.add_argument("--output-dir",type=Path)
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
        p.error("Use original baseline, fresh output, valid port and timeouts")
    model=a.model_path.resolve(strict=True)
    manifest,prior,_=baseline(a.baseline_dir,model)
    probe=json.loads(subprocess.check_output([sys.executable,"-c",
        "import json,torch; from importlib.metadata import version; "
        "print(json.dumps(dict(torch=str(torch.__version__),cuda=torch.version.cuda,"
        "gpu=torch.cuda.get_device_name(0),capability=torch.cuda.get_device_capability(0),"
        "transformers=version('transformers'))))"],text=True,timeout=120))
    if any(probe[k]!=prior[k] for k in probe):
        p.error("Use original baseline environment")
    a.output_dir.mkdir(parents=True)
    save(a.output_dir/"workload.json",manifest)
    meta=dict(schema=1,model=str(model),runtime=probe,workload_sha256=digest(manifest),
              commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
              profiles=PROFILES,batch_budget=4096,records=[],activation={},wave_metrics={},complete=False)
    reports={}
    try:
        for name in PROFILES:
            folder=a.output_dir/name
            record=run_engine(name,model,a.port,folder,manifest,a.startup_timeout,
                              launch_command=command(name,model,a.port),
                              checkpoint=checkpoint_writer(a.port,folder/"case_metrics.json"))
            report=load(folder/"report.json")
            validate_report(report,manifest)
            meta["records"].append(record)
            reports[name]=report
            meta["activation"][name]=verify_activation(name,(folder/"server.log").read_text(errors="replace"),
                                                       load(folder/"final_server_metrics.json"))
            meta["wave_metrics"][name]=measure_deltas(load(folder/"case_metrics.json"),report)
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
