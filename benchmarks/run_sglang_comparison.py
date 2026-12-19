"""Extend an existing Linux FP16 benchmark with isolated SGLang 0.4.9.post6."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from importlib.metadata import version

from benchmarks.benchmark_cross_engine import MODEL, compare_reports, digest, save
from benchmarks.run_linux_fp16_comparison import (
    PORT, ROOT, configure_linux_threading, run_engine, vllm_capacity,
)

BASE_ENGINES = ("vllm", "isocline")
SGLANG_VERSION = "0.4.9.post6"


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def command(python, model, port, backend="flashinfer"):
    if backend not in ("flashinfer", "triton"):
        raise ValueError("Unsupported attention backend")
    return [str(python), "-u", "-m", "sglang.launch_server",
            "--model-path", str(model), "--served-model-name", MODEL,
            "--host", "127.0.0.1", "--port", str(port),
            "--dtype", "half", "--kv-cache-dtype", "auto",
            "--context-length", "2048", "--max-running-requests", "32",
            "--chunked-prefill-size", "256", "--max-prefill-tokens", "256",
            "--page-size", "16", "--max-total-tokens", "16384",
            "--mem-fraction-static", "0.70", "--disable-radix-cache",
            "--cuda-graph-max-bs", "32", "--attention-backend", backend,
            "--sampling-backend", "flashinfer" if backend == "flashinfer" else "pytorch"]


def sglang_capacity(log):
    # Match the initialized scheduler's line, not ServerArgs.max_total_tokens.
    values = [int(v) for v in re.findall(
        r"max_total_num_tokens=(\d+),\s*chunked_prefill_size=", log)]
    slots = values[-1] if values else None
    return dict(source="sglang_scheduler_startup_log", observed_slots=slots,
                requested_page_size=16, verified=bool(slots and len(set(values)) == 1))


def capture_capacity(engine, port, folder):
    return sglang_capacity((folder/"server.log").read_text(encoding="utf-8", errors="replace"))


def validate_report(report, manifest):
    if report.get("workload_sha256") != digest(manifest) or report.get("complete") is not True:
        raise ValueError("Incomplete or mismatched baseline report")
    expected = {c["id"]: c for c in manifest["cases"]}
    runs = report["runs"]
    if len(runs) != len(expected) or {r["id"] for r in runs} != set(expected):
        raise ValueError("Report trial IDs do not match manifest")
    for r in runs:
        c = expected[r["id"]]
        if any(r[k] != c[k] for k in ("prompt_tokens", "concurrency", "cap", "repeat")):
            raise ValueError("Report trial geometry does not match manifest")
        s = r["summary"]
        n = len(c["requests"])
        if (s["requested"] != n or s["successful"] != n or s["failed"] != 0
                or s["prompt_mismatches"] != 0 or s["input_tokens"] != n*c["prompt_tokens"]):
            raise ValueError("Report has incomplete or unequal token workload")
        if s["fixed_budget_qualified"] and (s["output_tokens"] != n*c["cap"]
                                           or s["early_or_nonlength"] != 0):
            raise ValueError("Inconsistent fixed-budget report")


def baseline(directory, model):
    manifest = load(directory/"workload.json")
    meta = load(directory/"summary.json")
    if (manifest.get("schema") != 1 or manifest.get("model") != MODEL
            or manifest.get("model_snapshot") != model.name
            or Path(meta["model"]).name != model.name):
        raise ValueError("Use the same resolved model snapshot as the baseline")
    if meta.get("complete") is not True or meta.get("workload_sha256") != digest(manifest):
        raise ValueError("Baseline summary does not match workload")
    cases = manifest["cases"]
    if not cases or len({c["id"] for c in cases}) != len(cases):
        raise ValueError("Empty or duplicate manifest trials")
    for case in cases:
        p, cap, concurrency = (case[k] for k in ("prompt_tokens", "cap", "concurrency"))
        if (not 64 <= p <= 1920 or not 1 <= cap <= 128 or not 1 <= concurrency <= 32
                or p+cap > 2048 or concurrency*(p+cap+15) > 16384
                or len(case["warmup"]) != concurrency or len(case["requests"]) < concurrency
                or any(prompt["prompt_tokens"] != p for prompt in case["warmup"]+case["requests"])):
            raise ValueError("Unsupported manifest geometry")
    reports = {name: load(directory/name/"report.json") for name in BASE_ENGINES}
    for report in reports.values():
        validate_report(report, manifest)
    return manifest, meta, reports


def comparison(reports):
    rows = compare_reports(reports)
    for row in rows:
        # Historical capacity mismatch; never promote to capacity-qualified.
        row["matched_capacity_qualified"] = False
        rates = row["engines"]
        if row["fixed_budget_qualified"]:
            for name in BASE_ENGINES:
                row[f"{name}_over_sglang"] = (rates[name]["median_actual_output_tps"] /
                                              rates["sglang"]["median_actual_output_tps"])
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline-dir", type=Path, required=True)
    p.add_argument("--model-path", type=Path, required=True)
    p.add_argument("--sglang-python", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--port", type=int, default=PORT)
    p.add_argument("--startup-timeout", type=float, default=1200)
    p.add_argument("--attention-backend", choices=("flashinfer", "triton"), default="flashinfer")
    a = p.parse_args()
    if sys.platform != "linux":
        p.error("Linux only")
    if a.output_dir.exists() or not 1 <= a.port <= 65535 or a.startup_timeout <= 0:
        p.error("Fresh output directory, valid port and positive timeout required")
    configure_linux_threading()
    model = a.model_path.resolve(strict=True)
    server_python = a.sglang_python.absolute()
    if not server_python.is_file() or server_python.resolve() == Path(sys.executable).resolve():
        p.error("Use a separate SGLang environment")
    manifest, prior, reports = baseline(a.baseline_dir, model)
    launch_env = dict(os.environ)
    launch_env["PATH"] = str(server_python.parent)+os.pathsep+launch_env.get("PATH", "")
    launch_env["CONDA_PREFIX"] = str(server_python.parent.parent)
    launch_env["HF_HUB_OFFLINE"] = "1"
    launch_env["TRANSFORMERS_OFFLINE"] = "1"
    # Query CUDA in a disposable child, not the benchmark client process.
    probe = json.loads(subprocess.check_output([str(server_python), "-c",
        "import json,torch; from importlib.metadata import version; "
        "print(json.dumps(dict(sglang=version('sglang'), torch=str(torch.__version__), "
        "cuda=torch.version.cuda, transformers=version('transformers'), "
        "flashinfer=version('flashinfer-python'), sgl_kernel=version('sgl-kernel'), "
        "gpu=torch.cuda.get_device_name(0), capability=torch.cuda.get_device_capability(0))))"],
        env=launch_env, text=True, timeout=120))
    if probe["sglang"] != SGLANG_VERSION:
        p.error("This launcher is qualified for SGLang "+SGLANG_VERSION)
    if any(probe[k] != prior[k] for k in ("gpu", "capability", "cuda")):
        p.error("GPU or CUDA runtime differs from baseline")
    a.output_dir.mkdir(parents=True)
    save(a.output_dir/"workload.json", manifest)
    save(a.output_dir/"baseline_summary.json", prior)
    # Preserve the two raw baseline reports and capture original vLLM actual capacity.
    for name, report in reports.items():
        dest = a.output_dir/name
        dest.mkdir()
        save(dest/"report.json", report)
    vcap = vllm_capacity((a.baseline_dir/"vllm/server.log").read_text(
        encoding="utf-8", errors="replace"))
    meta = dict(schema=1, workload_sha256=digest(manifest), model=str(model),
                baseline_dir=str(a.baseline_dir.resolve()), baseline_commit=prior["commit"],
                baseline_capacity={"vllm":vcap, "isocline":{"verified":False}},
                commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                               text=True).strip(),
                sglang_runtime=probe, client_python=sys.executable,
                client_httpx=version("httpx"), attention_backend=a.attention_backend,
                comparison_scope="workload_matched_only", capacity_matched=False,
                complete=False, all_fixed_budget=False)
    save(a.output_dir/"summary.json", meta)
    try:
        meta["sglang"] = run_engine("sglang", model, a.port, a.output_dir/"sglang",
            manifest, a.startup_timeout,
            launch_command=command(server_python, model, a.port, a.attention_backend),
            launch_env=launch_env, capacity_reader=capture_capacity)
        reports["sglang"] = load(a.output_dir/"sglang/report.json")
        validate_report(reports["sglang"], manifest)
        meta["comparison"] = comparison(reports)
        meta["complete"] = True
        meta["all_fixed_budget"] = all(row["fixed_budget_qualified"] for row in meta["comparison"])
    except Exception as exc:
        meta["error"] = repr(exc)
        raise
    finally:
        save(a.output_dir/"summary.json", meta)
        print(json.dumps(meta, indent=2), flush=True)
    if not meta["all_fixed_budget"]:
        raise SystemExit("Workload completed but fixed-output-budget qualification failed")


if __name__ == "__main__":
    main()
