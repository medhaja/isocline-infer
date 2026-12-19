"""Isocline FP16 attention ablation; same saved workload, bracketed reference."""
import argparse
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time

from benchmarks.benchmark_cross_engine import MODEL, compare_reports, digest, save
from benchmarks.run_linux_fp16_comparison import (
    ROOT, PORT, configure_linux_threading, iso_serve, run_engine,
)
from benchmarks.run_sglang_comparison import baseline, load, validate_report

PROFILES = {
    "reference_before": ("0", "reference"),
    "native_decode": ("1", "reference"),
    "guarded_prefill": ("0", "guarded"),
    "native_and_guarded": ("1", "guarded"),
    "reference_after": ("0", "reference"),
}
REFERENCES = ("reference_before", "reference_after")


def overrides(profile):
    native, prefill = PROFILES[profile]
    return dict(ISOCLINE_INFER_NATIVE_PAGED_ATTENTION=native,
                ISOCLINE_INFER_PREFILL_ATTENTION=prefill)


def command(profile, model, port):
    if profile not in PROFILES:
        raise ValueError(profile)
    return [sys.executable, "-u", "-m", "benchmarks.run_linux_attention_ablation",
            "--serve-profile", profile, "--model-path", str(model), "--port", str(port)]


def hashes(report, row):
    result = {}
    for trial in report["runs"]:
        if any(trial[k] != row[k] for k in ("prompt_tokens", "concurrency", "cap")):
            continue
        for r in trial["rows"]:
            k = (trial["id"], r["index"])
            if k in result:
                raise ValueError("Duplicate response index")
            result[k] = r["text_sha256"]
    if not result:
        raise ValueError("Missing measured output hashes")
    return result


def summarize(reports, records, *, profiles=PROFILES, references=REFERENCES):
    if set(reports) != set(profiles):
        raise ValueError("Require both reference runs and all configured variants")
    capacity = {r["engine"]:r.get("capacity", {}) for r in records}
    matched = all(capacity.get(name, {}).get("verified") is True and
                  capacity[name].get("observed_slots") == 16384 and
                  capacity[name].get("observed_blocks") == 1024 for name in profiles)
    rows = compare_reports(reports)
    for row in rows:
        rates = row["engines"]
        # Four reference trials: pool trial rates, do not average derived ratios.
        ref_rates = [t["summary"]["actual_output_tps"] for name in references
                     for t in reports[name]["runs"] if all(
                         t[k] == row[k] for k in ("prompt_tokens", "concurrency", "cap"))]
        ref = statistics.median(ref_rates)
        first, last = [rates[n]["median_actual_output_tps"] for n in references]
        drift = abs(last-first)/first
        row.update(reference_tps=ref, reference_relative_drift=drift,
                   reference_stable=drift <= .10, capacity_matched=matched)
        base = hashes(reports[references[0]], row)
        tail = hashes(reports[references[1]], row)
        if set(base) != set(tail):
            raise ValueError("Reference response indices mismatch")
        row["reference_text_mismatches"] = sum(base[k] != tail[k] for k in base)
        for name in profiles:
            actual = hashes(reports[name], row)
            if set(actual) != set(base):
                raise ValueError("Response indices differ from reference")
            result = rates[name]
            result["text_mismatches_vs_first_reference"] = sum(actual[k]!=base[k] for k in base)
            result["text_mismatches_vs_last_reference"] = sum(actual[k]!=tail[k] for k in base)
            result["compared_responses"] = len(base)
            if row["fixed_budget_qualified"]:
                result["speedup_vs_reference"] = result["median_actual_output_tps"]/ref
            result["conservative_candidate"] = (name not in references
                and row["fixed_budget_qualified"] and matched and row["reference_stable"]
                and row["reference_text_mismatches"] == 0
                and result["text_mismatches_vs_first_reference"] == 0
                and result["text_mismatches_vs_last_reference"] == 0
                and result.get("speedup_vs_reference",0) > 1.10)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-path", type=Path, required=True)
    p.add_argument("--baseline-dir", type=Path)
    p.add_argument("--output-dir", type=Path)
    p.add_argument("--port", type=int, default=PORT)
    p.add_argument("--startup-timeout", type=float, default=1200)
    p.add_argument("--serve-profile", choices=PROFILES, help=argparse.SUPPRESS)
    a = p.parse_args()
    if sys.platform != "linux":
        p.error("Linux only")
    configure_linux_threading()
    if a.serve_profile:
        iso_serve(a.model_path, a.port, attention_overrides=overrides(a.serve_profile))
        return
    if (a.baseline_dir is None or a.output_dir is None or a.output_dir.exists()
            or not 1 <= a.port <= 65535 or a.startup_timeout <= 0):
        p.error("Provide baseline and fresh output directory, valid port and positive timeout")
    model = a.model_path.resolve(strict=True)
    manifest, prior, _ = baseline(a.baseline_dir, model)
    probe = json.loads(subprocess.check_output([sys.executable,"-c",
        "import json,torch; from importlib.metadata import version; "
        "print(json.dumps(dict(torch=str(torch.__version__),cuda=torch.version.cuda,"
        "gpu=torch.cuda.get_device_name(0),capability=torch.cuda.get_device_capability(0),"
        "transformers=version('transformers'))))"],text=True,timeout=120))
    if any(probe[k] != prior[k] for k in ("torch","cuda","gpu","capability","transformers")):
        p.error("Use the same baseline Isocline environment")
    a.output_dir.mkdir(parents=True)
    save(a.output_dir/"workload.json",manifest)
    meta = dict(schema=1, model=str(model), workload_sha256=digest(manifest),
                historical_baseline_commit=prior["commit"], runtime=probe,
                commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
                profiles={k:overrides(k) for k in PROFILES}, records=[], complete=False)
    save(a.output_dir/"summary.json",meta)
    reports = {}
    try:
        for name in PROFILES:
            print(f"=== {name} ===",flush=True)
            record = run_engine(name, model, a.port, a.output_dir/name, manifest,
                a.startup_timeout, launch_command=command(name,model,a.port))
            meta["records"].append(record)
            reports[name] = load(a.output_dir/name/"report.json")
            validate_report(reports[name],manifest)
            save(a.output_dir/"summary.json",meta)
            time.sleep(5)
        meta["comparison"] = summarize(reports,meta["records"])
        meta["complete"] = True
        meta["all_fixed_budget"] = all(row["fixed_budget_qualified"] for row in meta["comparison"])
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
