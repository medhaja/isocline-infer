"""Measure idle admission windows with the previously qualified paired KV path.

No change to numerical kernels, graph policy, prompt workload, or KV capacity.
Compare 0 ms before/after controls; report both throughput and TTFT tradeoff.
"""
import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
import time

from benchmarks.benchmark_cross_engine import digest, save
from benchmarks.run_linux_attention_ablation import summarize
from benchmarks.run_linux_fp16_comparison import (
    ROOT, PORT, configure_linux_threading, iso_serve, run_engine,
)
from benchmarks.run_linux_paired_decode_ablation import (
    overrides as paired_overrides, verify_serving, logit_gate, nll_gate, WIDTHS,
)
from benchmarks.run_linux_scheduler_budget import checkpoint_writer, measure_deltas
from benchmarks.run_sglang_comparison import baseline, load, validate_report
from isocline_infer.server.idle_coalesce import FLAG

PROFILES = dict(reference_before=0, coalesce_2=2, coalesce_5=5,
                coalesce_10=10, reference_after=0)
COUNTERS = ("windows", "waited_ms", "initial_requests", "additional_requests",
            "full_windows", "first_batch_requests")


def overrides(profile):
    return dict(paired_overrides("paired"), **{FLAG: str(PROFILES[profile])})


def qualified_proof(q, manifest, model):
    return (q.get("complete") is True and "paired" in q.get("qualified", [])
            and q.get("model")==str(model) and q.get("workload_sha256")==digest(manifest)
            and set(q["results"]["paired"])=={str(w) for w in WIDTHS}
            and all(logit_gate(r,"paired") for r in q["results"]["paired"].values())
            and nll_gate(q["nll"]["off"],q["nll"]["paired"],"paired"))


def validate_stats(s, ms):
    if s.get("configured_ms") != ms:
        raise ValueError("Wrong coalescing window")
    for k in COUNTERS:
        if (k not in s or isinstance(s[k],bool) or not isinstance(s[k],(int,float))
                or not math.isfinite(s[k]) or s[k]<0 or (k!="waited_ms" and type(s[k]) is not int)):
            raise ValueError(f"Invalid coalescing counter {k}")
    if (s["initial_requests"]<s["windows"] or s["full_windows"]>s["windows"]
            or s["first_batch_requests"] != s["initial_requests"]+s["additional_requests"]):
        raise ValueError("Inconsistent admission counters")
    if not ms and (s["additional_requests"] or s["waited_ms"]):
        raise ValueError("Disabled control unexpectedly waited")


def measure_coalescing(snapshots, report, ms):
    by_case = {}
    for snap in snapshots:
        key = (snap["case"],snap["phase"])
        if key in by_case or snap.get("unsettled"):
            raise ValueError("Duplicate or unsettled snapshot")
        state = snap["metrics"]["idle_coalesce"]
        validate_stats(state,ms)
        by_case[key] = state
    result = []
    for trial in report["runs"]:
        case = trial["id"]
        a = by_case[(case,"after_warmup")]
        b = by_case[(case,"after_measured")]
        d = {k:b[k]-a[k] for k in COUNTERS}
        validate_stats(dict(configured_ms=ms,**d),ms)
        if not d["windows"] or d["first_batch_requests"]>len(trial["rows"]):
            raise ValueError("Cold admission wave counters disagree with measured requests")
        result.append(dict(case=case,concurrency=trial["concurrency"],
                           **d,mean_first_batch_requests=d["first_batch_requests"]/d["windows"],
                           mean_wait_ms=d["waited_ms"]/d["windows"]))
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-path",type=Path,required=True)
    p.add_argument("--baseline-dir",type=Path)
    p.add_argument("--parity-dir",type=Path)
    p.add_argument("--output-dir",type=Path)
    p.add_argument("--port",type=int,default=PORT)
    p.add_argument("--startup-timeout",type=float,default=1200)
    p.add_argument("--cooldown-seconds",type=float,default=20)
    p.add_argument("--reverse",action="store_true")
    p.add_argument("--serve-profile",choices=PROFILES,help=argparse.SUPPRESS)
    a=p.parse_args()
    if sys.platform!="linux": p.error("Linux only")
    configure_linux_threading()
    if a.serve_profile:
        iso_serve(a.model_path,a.port,attention_overrides=overrides(a.serve_profile),batch_budget=4096)
        return
    if (a.baseline_dir is None or a.parity_dir is None or a.output_dir is None
            or a.output_dir.exists() or not 1<=a.port<=65535
            or not math.isfinite(a.startup_timeout) or a.startup_timeout<=0
            or not math.isfinite(a.cooldown_seconds) or a.cooldown_seconds<0):
        p.error("Require baseline, historical paired qualification, fresh output directory")
    model=a.model_path.resolve(strict=True)
    manifest,prior,_=baseline(a.baseline_dir,model)
    q=load(a.parity_dir/"summary.json")
    if not qualified_proof(q,manifest,model):
        p.error("Require previously qualified exact paired-KV logits and NLL")
    probe=json.loads(subprocess.check_output([sys.executable,"-c",
        "import json; from benchmarks.run_linux_fused_w8a8_ablation import runtime_probe; print(json.dumps(runtime_probe()))"],
        text=True,timeout=120))
    if probe!=q["runtime"] or any(probe[k]!=prior[k] for k in probe):
        p.error("Runtime mismatch")
    commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    subprocess.check_call(["git","merge-base","--is-ancestor",q["commit"],commit],cwd=ROOT)
    profiles=PROFILES.copy()
    if a.reverse:
        profiles={k:PROFILES[k] for k in ("reference_before","coalesce_10","coalesce_5","coalesce_2","reference_after")}
    a.output_dir.mkdir(parents=True)
    save(a.output_dir/"workload.json",manifest)
    meta=dict(schema=1,model=str(model),runtime=probe,commit=commit,
              historical_paired_qualification_commit=q["commit"],
              workload_sha256=digest(manifest),profiles=profiles,batch_budget=4096,
              records=[],activation={},wave_metrics={},coalescing={},complete=False)
    reports={}
    save(a.output_dir/"summary.json",meta)
    try:
        for name,ms in profiles.items():
            folder=a.output_dir/name
            print(f"=== {name} ({ms} ms) ===",flush=True)
            cmd=[sys.executable,"-u","-m","benchmarks.run_linux_idle_coalesce",
                 "--serve-profile",name,"--model-path",str(model),"--port",str(a.port)]
            rec=run_engine(name,model,a.port,folder,manifest,a.startup_timeout,
                           launch_command=cmd,
                           checkpoint=checkpoint_writer(a.port,folder/"case_metrics.json"))
            meta["records"].append(rec)
            report=reports[name]=load(folder/"report.json")
            validate_report(report,manifest)
            final=load(folder/"final_server_metrics.json")
            meta["activation"][name]=verify_serving("paired",final)
            validate_stats(final["idle_coalesce"],ms)
            marker="[Isocline Infer] W8A8 calibration: "
            calibration=[json.loads(line.split(marker,1)[1]) for line in
                         (folder/"server.log").read_text(errors="replace").splitlines() if marker in line]
            if len(calibration)!=1 or any(calibration[0][k]!=q["calibration"][k] for k in
                    ("calibration_sha256","alpha","projections","tokens")):
                raise ValueError("Serving calibration mismatch")
            snapshots=load(folder/"case_metrics.json")
            meta["wave_metrics"][name]=measure_deltas(snapshots,report)
            meta["coalescing"][name]=measure_coalescing(snapshots,report,ms)
            save(a.output_dir/"summary.json",meta)
            time.sleep(a.cooldown_seconds)
        meta["comparison"]=summarize(reports,meta["records"],profiles=profiles)
        meta["all_fixed_budget"]=all(row["fixed_budget_qualified"] for row in meta["comparison"])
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
