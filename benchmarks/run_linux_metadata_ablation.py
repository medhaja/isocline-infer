"""Compare original and packed FP16 metadata at the experimental 4096 budget."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

from benchmarks.benchmark_cross_engine import digest,save
from benchmarks.run_linux_attention_ablation import summarize
from benchmarks.run_linux_fp16_comparison import ROOT,PORT,configure_linux_threading,iso_serve,run_engine
from benchmarks.run_linux_scheduler_budget import checkpoint_writer,measure_deltas
from benchmarks.run_sglang_comparison import baseline,load,validate_report

PROFILES = dict(reference_before=False,packed_metadata=True,reference_after=False)
FUSED_PROFILES = dict(reference_before=False,fused_graph=True,reference_after=False)


def overrides(name,diagnostic=False,fused_ablation=False):
    profiles=FUSED_PROFILES if fused_ablation else PROFILES
    return dict(ISOCLINE_INFER_NATIVE_PAGED_ATTENTION="0",
                ISOCLINE_INFER_PREFILL_ATTENTION="reference",
                ISOCLINE_INFER_PACKED_BATCH_METADATA=str(int(fused_ablation or profiles[name])),
                ISOCLINE_INFER_FUSED_GRAPH_METADATA=str(int(fused_ablation and profiles[name])),
                ISOCLINE_INFER_PROFILE=str(int(diagnostic)),
                ISOCLINE_INFER_GRAPH_PROFILE=str(int(diagnostic)))


def command(name,model,port,diagnostic=False,fused_ablation=False):
    if name not in (FUSED_PROFILES if fused_ablation else PROFILES):
        raise ValueError(name)
    return [sys.executable,"-u","-m","benchmarks.run_linux_metadata_ablation",
            "--serve-profile",name,"--model-path",str(model),"--port",str(port)]+(
            ["--profile-host"] if diagnostic else [])+(["--fused-graph-ablation"] if fused_ablation else [])


def verify_activation(name,metrics,fused_ablation=False):
    s=metrics["scheduler"]
    packed=s["kv"].get("packed_batch_metadata")
    if fused_ablation or PROFILES[name]:
        if not packed or packed["builds"]!=s["iterations"] or packed["int64_values"]<=0:
            raise RuntimeError("Packed metadata not active on every scheduled batch")
    elif packed is not None:
        raise RuntimeError("Packed metadata unexpectedly active in reference")
    if fused_ablation:
        g=s["kv"]["decode_graphs"]
        expected=FUSED_PROFILES[name]
        if g["fused_metadata_enabled"]!=expected or (
                expected and not g["fused_metadata_updates"]==g["metadata_reuse_updates"]>0) or (
                not expected and g["fused_metadata_updates"]):
            raise RuntimeError("Fused graph metadata activation mismatch")
        return dict(packed=packed,fused_updates=g["fused_metadata_updates"],
                    metadata_reuse_updates=g["metadata_reuse_updates"])
    return packed


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-path",type=Path,required=True)
    p.add_argument("--baseline-dir",type=Path)
    p.add_argument("--output-dir",type=Path)
    p.add_argument("--startup-timeout",type=float,default=1200)
    p.add_argument("--cooldown-seconds",type=float,default=15)
    p.add_argument("--port",type=int,default=PORT)
    p.add_argument("--include-host-diagnostic",action="store_true")
    p.add_argument("--fused-graph-ablation",action="store_true")
    p.add_argument("--serve-profile",choices=tuple(set(PROFILES)|set(FUSED_PROFILES)),help=argparse.SUPPRESS)
    p.add_argument("--profile-host",action="store_true",help=argparse.SUPPRESS)
    a=p.parse_args()
    if sys.platform!="linux":
        p.error("Linux only")
    configure_linux_threading()
    profiles=FUSED_PROFILES if a.fused_graph_ablation else PROFILES
    if a.serve_profile:
        iso_serve(a.model_path,a.port,attention_overrides=overrides(a.serve_profile,a.profile_host,a.fused_graph_ablation),
                  batch_budget=4096)
        return
    if (a.baseline_dir is None or a.output_dir is None or a.output_dir.exists()
            or not 1<=a.port<=65535 or a.startup_timeout<=0 or a.cooldown_seconds<0 or a.profile_host):
        p.error("Provide baseline and fresh output directory, valid port and timeouts")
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
              batch_budget=4096,profiles=profiles,fused_graph_ablation=a.fused_graph_ablation,records=[],wave_metrics={},
              activation={},host_diagnostics={},complete=False)
    save(a.output_dir/"summary.json",meta)
    reports={}
    def one(name,folder,work,diagnostic=False):
        rec=run_engine(folder.name,model,a.port,folder,work,a.startup_timeout,
                    launch_command=command(name,model,a.port,diagnostic,a.fused_graph_ablation),
                    checkpoint=checkpoint_writer(a.port,folder/"case_metrics.json"))
        report=load(folder/"report.json")
        validate_report(report,work)
        active=verify_activation(name,load(folder/"final_server_metrics.json"),a.fused_graph_ablation)
        waves=measure_deltas(load(folder/"case_metrics.json"),report)
        return rec,report,active,waves
    try:
        for name in profiles:
            record,report,active,waves=one(name,a.output_dir/name,manifest)
            meta["records"].append(record)
            reports[name]=report
            meta["activation"][name]=active
            meta["wave_metrics"][name]=waves
            save(a.output_dir/"summary.json",meta)
            time.sleep(a.cooldown_seconds)
        meta["comparison"]=summarize(reports,meta["records"],profiles=profiles)
        meta["complete"]=True
        meta["all_fixed_budget"]=all(row["fixed_budget_qualified"] for row in meta["comparison"])
        save(a.output_dir/"summary.json",meta)
        if a.include_host_diagnostic:
            work={**manifest,"cases":[c for c in manifest["cases"] if c["concurrency"] in (16,32) and c["repeat"]==1]}
            if not work["cases"]:
                raise ValueError("No diagnostic cases")
            save(a.output_dir/"host_diagnostic_workload.json",work)
            for name in ("reference_before","fused_graph" if a.fused_graph_ablation else "packed_metadata"):
                folder=a.output_dir/("host_"+name)
                rec,report,active,waves=one(name,folder,work,True)
                meta["host_diagnostics"][name]=dict(record=rec,activation=active,
                    wave_metrics=waves,workload_sha256=digest(work),
                    scope="instrumented; excluded from throughput comparison")
                save(a.output_dir/"summary.json",meta)
                time.sleep(a.cooldown_seconds)
    except Exception as exc:
        meta["error"]=repr(exc)
        raise
    finally:
        save(a.output_dir/"summary.json",meta)
        print(json.dumps(meta,indent=2),flush=True)
    if not meta["all_fixed_budget"]:
        raise SystemExit("Fixed-output-budget qualification failed")


if __name__=="__main__":
    main()
