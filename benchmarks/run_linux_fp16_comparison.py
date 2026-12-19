"""Owner-run Linux FP16 matched-capacity comparison of Isocline Infer and vLLM."""
import argparse
import asyncio
import json
import os
import re
from pathlib import Path
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from importlib.metadata import version

from benchmarks.benchmark_cross_engine import MODEL, benchmark, compare_reports, digest, save, workloads

PORT = 8011
ROOT = Path(__file__).resolve().parents[1]


def configure_linux_threading():
    """Keep Conda MKL and PyTorch on the same GNU OpenMP runtime.

    Call before importing transformers/NumPy or spawning any CUDA/server
    process; changing this after MKL initialization is too late.
    The setting is local to this benchmark process and its children.
    """
    os.environ["MKL_THREADING_LAYER"] = "GNU"
    os.environ.pop("MKL_SERVICE_FORCE_INTEL", None)


def available(port):
    with socket.socket() as sock:
        sock.settimeout(.5)
        return sock.connect_ex(("127.0.0.1", port)) != 0


def query_gpu():
    return subprocess.check_output(["nvidia-smi", "-i", "0",
        "--query-gpu=memory.used,temperature.gpu,power.draw,clocks.sm",
        "--format=csv,noheader,nounits"], text=True, timeout=5).strip()


def sample_gpu(path, stop):
    with path.open("w", encoding="utf-8") as file:
        file.write("monotonic_s,memory_used_MiB,temperature_C,power_W,sm_clock_MHz\n")
        while not stop.is_set():
            try:
                result = query_gpu()
                if len(result.splitlines()) == 1:
                    file.write(f"{time.monotonic()},{result}\n")
                    file.flush()
            except (OSError, subprocess.SubprocessError):
                pass
            stop.wait(1)


def iso_serve(model, port, *, attention_overrides=None, batch_budget=256):
    from run_isocline_infer_v2 import plan, serve
    p = plan("small-fp16", model_path=model, port=port)
    p["config"].update(enable_prefix_cache=False, num_blocks=1024,
                       block_size=16, max_running_requests=32,
                       max_batched_tokens=batch_budget, max_prompt_tokens=1920,
                       max_output_tokens=128)
    if attention_overrides is not None:
        p["environment"].update(attention_overrides)
    print(json.dumps(p, indent=2), flush=True)
    serve(p)


def command(engine, model, port):
    if engine == "isocline":
        return [sys.executable, "-u", "-m", "benchmarks.run_linux_fp16_comparison",
                "--serve-isocline", "--model-path", str(model), "--port", str(port)]
    if engine == "vllm":
        return [sys.executable, "-u", "-m", "vllm.entrypoints.openai.api_server",
                "--model", str(model), "--served-model-name", MODEL,
                "--dtype", "half", "--host", "127.0.0.1", "--port", str(port),
                "--max-model-len", "2048", "--max-num-seqs", "32",
                "--max-num-batched-tokens", "256", "--enable-chunked-prefill",
                "--block-size", "16", "--num-gpu-blocks-override", "1024",
                "--no-enable-prefix-caching", "--gpu-memory-utilization", "0.80",
                "--generation-config", "vllm", "--disable-log-requests"]
    raise ValueError(engine)


def wait_ready(proc, port, timeout):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    start = time.perf_counter()
    while time.perf_counter()-start < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"Server exited: {proc.returncode}")
        try:
            with opener.open(f"http://127.0.0.1:{port}/v1/models", timeout=2) as response:
                models = json.load(response)
                if any(row.get("id") == MODEL for row in models.get("data", [])):
                    return time.perf_counter()-start
        except (OSError, ValueError):
            pass
        time.sleep(1)
    raise TimeoutError("Launcher startup timeout")


def stop_group(proc):
    # Only signal the process group created by this runner, never a foreign PID.
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    proc.wait(timeout=10)


def vllm_capacity(log):
    """Use realized post-init capacity, never the requested override."""
    block_values = [int(v.replace(",", "")) for v in re.findall(
        r"initialization after num_gpu_blocks is:\s*([\d,]+)", log)]
    slot_values = [int(v.replace(",", "")) for v in re.findall(
        r"GPU KV cache size:\s*([\d,]+) tokens", log)]
    blocks = block_values[-1] if block_values else None
    slots = slot_values[-1] if slot_values else None
    verified = (len(set(block_values)) == 1 and len(set(slot_values)) == 1
                and blocks is not None and slots == blocks*16 and blocks > 0)
    return dict(source="vllm_post_initialization_log", observed_blocks=blocks,
                observed_slots=slots, verified=verified)


def isocline_capacity(metrics):
    scheduler = metrics.get("scheduler", {})
    kv = scheduler.get("kv", {})
    free, used = kv.get("free_blocks"), kv.get("used_physical_blocks")
    if any(type(v) is not int or v < 0 for v in (free, used)):
        return dict(source="isocline_scheduler_metrics", verified=False)
    blocks = free+used
    return dict(source="isocline_scheduler_metrics", observed_blocks=blocks,
                observed_slots=blocks*16, verified=blocks > 0,
                preemptions=scheduler.get("preemptions"),
                peak_running_requests=scheduler.get("peak_running_requests"))


def capacity_matched(records):
    """Strictly verify the requested 1024x16 pool for *both* engines."""
    return ({r["engine"] for r in records} == {"vllm", "isocline"} and
            all(r.get("capacity", {}).get("verified") is True and
                r["capacity"].get("observed_blocks") == 1024 and
                r["capacity"].get("observed_slots") == 16384 for r in records))


def capture_capacity(engine, port, folder):
    try:
        if engine == "vllm":
            return vllm_capacity((folder/"server.log").read_text(encoding="utf-8", errors="replace"))
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(f"http://127.0.0.1:{port}/metrics", timeout=5) as response:
            metrics = json.load(response)
        save(folder/"final_server_metrics.json", metrics)
        return isocline_capacity(metrics)
    except (OSError, ValueError, TypeError) as exc:
        return dict(verified=False, error=repr(exc))


def run_engine(engine, model, port, folder, manifest, startup_timeout, *,
               launch_command=None, launch_env=None, capacity_reader=capture_capacity,
               checkpoint=None):
    if not available(port):
        raise RuntimeError("Port already occupied; existing server left untouched")
    folder.mkdir()
    cmd = launch_command if launch_command is not None else command(engine, model, port)
    record = dict(engine=engine, command=cmd, baseline_gpu_sample=query_gpu())
    save(folder/"launch.json", record)
    stop = threading.Event()
    monitor = threading.Thread(target=sample_gpu, args=(folder/"gpu_samples.csv", stop), daemon=True)
    monitor.start()
    try:
        with (folder/"server.log").open("wb") as log:
            proc = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                    start_new_session=True, env=launch_env)
            try:
                record["startup_seconds"] = wait_ready(proc, port, startup_timeout)
                record["ready_gpu_sample"] = query_gpu()
                save(folder/"launch.json", record)
                print(f"{engine} READY after {record['startup_seconds']:.1f}s", flush=True)
                report = asyncio.run(benchmark(f"http://127.0.0.1:{port}", MODEL,
                                              manifest, folder/"report.json", checkpoint=checkpoint))
                record["complete"] = report["complete"]
                record["all_fixed_budget"] = report["all_fixed_budget"]
                record["capacity"] = capacity_reader(engine, port, folder)
            finally:
                stop_group(proc)
    except Exception as exc:
        record["complete"] = False
        record["error"] = repr(exc)
        raise
    finally:
        stop.set()
        monitor.join(timeout=10)
        save(folder/"launch.json", record)
    return record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-path", type=Path, required=True)
    p.add_argument("--port", type=int, default=PORT)
    p.add_argument("--output-dir", type=Path)
    p.add_argument("--engines", nargs="+", choices=("vllm", "isocline"), default=["vllm", "isocline"])
    p.add_argument("--lengths", nargs="+", type=int, default=[128])
    p.add_argument("--concurrency", nargs="+", type=int, default=[1,4,16,32])
    p.add_argument("--requests", type=int, default=32)
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--cap", type=int, default=32)
    p.add_argument("--startup-timeout", type=float, default=1200)
    p.add_argument("--serve-isocline", action="store_true", help=argparse.SUPPRESS)
    a = p.parse_args()
    if sys.platform == "linux":
        configure_linux_threading()
    if a.serve_isocline:
        iso_serve(a.model_path, a.port)
        return
    if sys.platform != "linux":
        p.error("Linux only")
    if a.output_dir is None or a.output_dir.exists():
        p.error("Fresh --output-dir required")
    if not 1 <= a.port <= 65535 or a.startup_timeout <= 0:
        p.error("Invalid port or timeout")
    if not 1 <= a.cap <= 128 or any(not 64 <= x <= 1920 for x in a.lengths):
        p.error("Prompt lengths must be 64..1920; output cap 1..128")
    if max(a.concurrency) > 32 or max(a.concurrency) * (max(a.lengths)+a.cap+15) > 1024*16:
        p.error("Worst-case workload exceeds matched 16,384-token KV capacity")
    if len(set(a.engines)) != len(a.engines):
        p.error("Duplicate engines")
    model = a.model_path.resolve()
    from transformers import AutoTokenizer
    # Probe CUDA in a short-lived child so the benchmark driver itself does
    # not reserve GPU context memory during either server's measurements.
    probe = json.loads(subprocess.check_output([sys.executable, "-c",
        "import json,torch; print(json.dumps(dict(torch=str(torch.__version__),"
        "cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0),"
        "capability=torch.cuda.get_device_capability(0))))"], text=True))
    if probe["capability"] != [8,6] or probe["gpu"] != "NVIDIA GeForce RTX 3060 Laptop GPU":
        p.error("Expected RTX 3060 Laptop SM86 CUDA device")
    tok = AutoTokenizer.from_pretrained(str(model), local_files_only=True)
    manifest = dict(schema=1, model_snapshot=model.name, model=MODEL,
                    cases=workloads(tok, a.lengths, a.concurrency, a.requests, a.repeats, a.cap))
    a.output_dir.mkdir(parents=True)
    save(a.output_dir/"workload.json", manifest)
    meta = dict(schema=1, commit=subprocess.check_output(["git","rev-parse","HEAD"],
                cwd=ROOT,text=True).strip(), **probe,
                vllm=version("vllm"), transformers=version("transformers"),
                model=str(model), mkl_threading_layer=os.environ["MKL_THREADING_LAYER"],
                workload_sha256=digest(manifest), engines=[], complete=False)
    save(a.output_dir/"summary.json", meta)
    for engine in a.engines:
        try:
            meta["engines"].append(run_engine(engine, model, a.port, a.output_dir/engine,
                                              manifest, a.startup_timeout))
        except Exception as exc:
            meta["engines"].append(dict(engine=engine, complete=False, error=repr(exc)))
            print(f"{engine} FAILED: {exc}", flush=True)
        save(a.output_dir/"summary.json", meta)
        time.sleep(5)
    meta["complete"] = all(x["complete"] for x in meta["engines"])
    if meta["complete"]:
        reports = {name:json.loads((a.output_dir/name/"report.json").read_text())
                   for name in a.engines}
        meta["comparison"] = compare_reports(reports)
        meta["capacity_matched"] = capacity_matched(meta["engines"])
        meta["comparison_scope"] = ("workload_and_capacity_matched" if meta["capacity_matched"]
                                    else "workload_matched_only")
        for row in meta["comparison"]:
            row["matched_capacity_qualified"] = (row["fixed_budget_qualified"] and
                                                 meta["capacity_matched"])
        if len(a.engines) > 1 and not meta["capacity_matched"]:
            print("WARNING: Actual KV capacities not verified as matched; "
                  "ratios are workload-only comparisons.", flush=True)
    save(a.output_dir/"summary.json", meta)
    print(json.dumps(meta, indent=2), flush=True)
    if not meta["complete"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
