"""FP16 scheduler token-budget sweep, plus a separate opt-in host diagnostic."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
import urllib.request

from benchmarks.benchmark_cross_engine import digest, save
from benchmarks.run_linux_attention_ablation import summarize
from benchmarks.run_linux_fp16_comparison import (
    ROOT, PORT, configure_linux_threading, iso_serve, run_engine,
)
from benchmarks.run_sglang_comparison import baseline, load, validate_report

PROFILES = dict(reference_before=256, budget_512=512, budget_1024=1024,
                budget_2048=2048, budget_4096=4096, reference_after=256)


def command(name, model, port, diagnostic=False):
    if name not in PROFILES:
        raise ValueError(name)
    return [sys.executable, "-u", "-m", "benchmarks.run_linux_scheduler_budget",
            "--serve-profile", name, "--model-path", str(model), "--port", str(port)
            ] + (["--profile-host"] if diagnostic else [])


def settled(metrics, completed):
    s = metrics.get("scheduler", {})
    return (metrics.get("ready") is True and metrics.get("fatal_error") is None
            and metrics.get("completed") == completed
            and metrics.get("accepted") == completed
            and metrics.get("outstanding_requests") == 0
            and metrics.get("failed") == 0
            and s.get("running") == 0 and s.get("waiting") == 0
            and type(metrics.get("generated_tokens")) is int
            and s.get("generated_tokens") == metrics["generated_tokens"])


def checkpoint_writer(port, path):
    """Fetch drained cumulative snapshots outside the timed HTTP waves."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    snapshots = []
    completed = 0

    def checkpoint(case, phase):
        nonlocal completed
        if phase not in ("after_warmup", "after_measured"):
            raise ValueError(phase)
        completed += len(case["warmup" if phase == "after_warmup" else "requests"])
        deadline = time.monotonic()+10
        while True:
            with opener.open(f"http://127.0.0.1:{port}/metrics", timeout=5) as response:
                snapshot = json.load(response)
            if settled(snapshot, completed):
                break
            if time.monotonic() >= deadline:
                save(path, snapshots + [dict(case=case["id"], phase=phase,
                     metrics=snapshot, unsettled=True)])
                raise RuntimeError("Scheduler counters did not settle; see case_metrics.json")
            time.sleep(.05)
        snapshots.append(dict(case=case["id"], phase=phase, metrics=snapshot))
        save(path, snapshots)
    return checkpoint


def measure_deltas(snapshots, report):
    by_case = {}
    for snap in snapshots:
        key = (snap["case"], snap["phase"])
        if key in by_case or snap.get("unsettled"):
            raise ValueError("Duplicate or unsettled snapshot")
        by_case[key] = snap["metrics"]
    rows = []
    for trial in report["runs"]:
        case = trial["id"]
        a = by_case[(case,"after_warmup")]["scheduler"]
        b = by_case[(case,"after_measured")]["scheduler"]
        ga, gb = a["kv"]["decode_graphs"], b["kv"]["decode_graphs"]
        def delta(before, after, key):
            n = after[key]-before[key]
            if n < 0:
                raise ValueError(f"Counter decreased: {key}")
            return n
        steps = delta(a,b,"iterations")
        generated = delta(a,b,"generated_tokens")
        replays = delta(ga,gb,"replays")
        fallbacks = delta(ga,gb,"fallbacks")
        graph_rows = delta(ga,gb,"real_rows")
        if generated != trial["summary"]["output_tokens"] or steps != replays+fallbacks:
            raise ValueError("Wave counters disagree with completed requests/steps")
        fallback_reasons = {k:v-ga["fallback_reasons"].get(k,0)
                            for k,v in gb["fallback_reasons"].items()}
        if any(v < 0 for v in fallback_reasons.values()) or sum(fallback_reasons.values()) != fallbacks:
            raise ValueError("Fallback counters disagree")
        rows.append(dict(case=case, concurrency=trial["concurrency"],
            iterations=steps, generated_tokens=generated,
            graph_replays=replays, graph_rows=graph_rows, fallbacks=fallbacks,
            fallback_reasons=fallback_reasons, captures=delta(ga,gb,"captures"),
            graph_step_fraction=replays/steps, graph_row_fraction=graph_rows/generated,
            preemptions=delta(a,b,"preemptions"),
            padding_rows=delta(ga,gb,"padding_rows"),
            mean_scheduled_tokens=(b["mean_batch_tokens"]*b["iterations"]-
                                   a["mean_batch_tokens"]*a["iterations"])/steps))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-path", type=Path, required=True)
    p.add_argument("--baseline-dir", type=Path)
    p.add_argument("--output-dir", type=Path)
    p.add_argument("--port", type=int, default=PORT)
    p.add_argument("--startup-timeout", type=float, default=1200)
    p.add_argument("--cooldown-seconds", type=float, default=15)
    p.add_argument("--include-host-diagnostic", action="store_true")
    p.add_argument("--serve-profile", choices=PROFILES, help=argparse.SUPPRESS)
    p.add_argument("--profile-host", action="store_true", help=argparse.SUPPRESS)
    a = p.parse_args()
    if sys.platform != "linux":
        p.error("Linux only")
    configure_linux_threading()
    if a.serve_profile:
        attention = dict(ISOCLINE_INFER_NATIVE_PAGED_ATTENTION="0",
                         ISOCLINE_INFER_PREFILL_ATTENTION="reference",
                         ISOCLINE_INFER_PROFILE=str(int(a.profile_host)),
                         ISOCLINE_INFER_GRAPH_PROFILE=str(int(a.profile_host)))
        iso_serve(a.model_path,a.port,attention_overrides=attention,
                  batch_budget=PROFILES[a.serve_profile])
        return
    if (a.baseline_dir is None or a.output_dir is None or a.output_dir.exists()
            or not 1 <= a.port <= 65535 or a.startup_timeout <= 0 or a.cooldown_seconds < 0
            or a.profile_host):
        p.error("Provide baseline and fresh output directory, valid timeouts")
    model = a.model_path.resolve(strict=True)
    manifest, prior, _ = baseline(a.baseline_dir,model)
    probe = json.loads(subprocess.check_output([sys.executable,"-c",
        "import json,torch; from importlib.metadata import version; "
        "print(json.dumps(dict(torch=str(torch.__version__),cuda=torch.version.cuda,"
        "gpu=torch.cuda.get_device_name(0),capability=torch.cuda.get_device_capability(0),"
        "transformers=version('transformers'))))"],text=True,timeout=120))
    if any(probe[k] != prior[k] for k in ("torch","cuda","gpu","capability","transformers")):
        p.error("Use the original baseline environment")
    a.output_dir.mkdir(parents=True)
    save(a.output_dir/"workload.json",manifest)
    meta = dict(schema=1, model=str(model), workload_sha256=digest(manifest),
                historical_baseline_commit=prior["commit"], runtime=probe,
                commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
                budgets=PROFILES, cooldown_seconds=a.cooldown_seconds,
                records=[], wave_metrics={}, complete=False)
    save(a.output_dir/"summary.json",meta)
    reports = {}
    try:
        for name in PROFILES:
            folder = a.output_dir/name
            print(f"=== {name}: {PROFILES[name]} tokens ===",flush=True)
            record = run_engine(name,model,a.port,folder,manifest,a.startup_timeout,
                launch_command=command(name,model,a.port),
                checkpoint=checkpoint_writer(a.port,folder/"case_metrics.json"))
            meta["records"].append(record)
            report = load(folder/"report.json")
            validate_report(report,manifest)
            reports[name] = report
            meta["wave_metrics"][name] = measure_deltas(load(folder/"case_metrics.json"),report)
            save(a.output_dir/"summary.json",meta)
            time.sleep(a.cooldown_seconds)
        meta["comparison"] = summarize(reports,meta["records"],profiles=PROFILES)
        meta["complete"] = True
        meta["all_fixed_budget"] = all(row["fixed_budget_qualified"] for row in meta["comparison"])
        save(a.output_dir/"summary.json",meta)
        if a.include_host_diagnostic:
            # Separate subset/digest, not part of the throughput comparison.
            diagnostic = {**manifest,"cases":[c for c in manifest["cases"]
                          if c["concurrency"] in (16,32) and c["repeat"] == 1]}
            if not diagnostic["cases"]:
                raise ValueError("No C16/C32 diagnostic cases")
            folder = a.output_dir/"host_diagnostic_256"
            save(a.output_dir/"host_diagnostic_workload.json",diagnostic)
            rec = run_engine("host_diagnostic_256",model,a.port,folder,diagnostic,a.startup_timeout,
                launch_command=command("reference_before",model,a.port,True),
                checkpoint=checkpoint_writer(a.port,folder/"case_metrics.json"))
            report = load(folder/"report.json")
            validate_report(report,diagnostic)
            meta["host_diagnostic"] = dict(record=rec, workload_sha256=digest(diagnostic),
                wave_metrics=measure_deltas(load(folder/"case_metrics.json"),report),
                scope="instrumented host timings only; excluded from throughput comparison")
    except Exception as exc:
        meta["error"] = repr(exc)
        raise
    finally:
        save(a.output_dir/"summary.json",meta)
        print(json.dumps(meta,indent=2),flush=True)
    if not meta["all_fixed_budget"]:
        raise SystemExit("Fixed-output-budget qualification failed")


if __name__ == "__main__":
    main()
