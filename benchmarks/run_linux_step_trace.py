"""Explain slow HTTP waves: per-step timing plus CPU, GPU and process load.

Runs the high-concurrency HTTP benchmark with each listed server setting, then
prints one line per measured wave. Diagnostic only.
"""
import argparse
import json
from pathlib import Path
import statistics
import subprocess
import sys
import threading
import time

from benchmarks.run_linux_fp16_comparison import ROOT

# Server settings to compare; list them A B B A so slow drift cancels out.
SERVERS = {"one": [], "two": ["--engine-process"], "int8": ["--engine-process", "--int8-gate-up"],
           "overlap": ["--engine-process", "--int8-gate-up", "--overlap"]}
ORDER = ("int8", "overlap", "overlap", "int8")
GPU_FIELDS = ("clocks.sm", "clocks.mem", "power.draw", "temperature.gpu", "clocks_throttle_reasons.active")
POWER_CAP, THERMAL, HARDWARE = 0x4, 0x20 | 0x40, 0x8 | 0x80


def number(text):
    try:
        return float(text)
    except ValueError:
        return None


def read(path):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return ""


def cpu_state():
    clocks = [number(read(p)) for p in Path("/sys/devices/system/cpu").glob("cpu[0-9]*/cpufreq/scaling_cur_freq")]
    clocks = sorted((c / 1000 for c in clocks if c), reverse=True)
    temp = None
    for hw in Path("/sys/class/hwmon").glob("hwmon*"):
        if read(hw / "name") in ("k10temp", "coretemp", "zenpower"):
            temp = number(read(hw / "temp1_input"))
    # The busiest cores matter: the engine is one Python thread.
    return dict(cpu_mhz=statistics.mean(clocks[:3]) if clocks else None,
                cpu_c=temp / 1000 if temp else None)


def role(command):
    if "resource_tracker" in command:
        return None
    if "--serve-profile" in command:
        return "http"
    if "multiprocessing.spawn" in command or "multiprocessing-fork" in command:
        return "engine"
    if "run_linux_high_concurrency_http" in command:
        return "client"
    return None


def process_seconds():
    out = {}
    for d in Path("/proc").glob("[0-9]*"):
        kind = role(read(d / "cmdline").replace("\0", " "))
        fields = read(d / "stat").rpartition(")")[2].split() if kind else None
        if fields:
            out[(kind, d.name)] = (int(fields[11]) + int(fields[12])) / 100
    return out


class Sampler:

    def __init__(self, interval=.5):
        self.interval, self.samples, self.gpu = interval, [], {}
        self.stop = threading.Event()

    def _gpu(self):
        for line in self.smi.stdout:
            v = [x.strip() for x in line.split(",")]
            if len(v) == len(GPU_FIELDS):
                reasons = int(v[4], 16) if v[4].startswith("0x") else 0
                self.gpu = dict(zip(("gpu_mhz", "mem_mhz", "gpu_w", "gpu_c"), map(number, v[:4])), reasons=reasons)

    def _loop(self):
        while not self.stop.wait(self.interval):
            self.samples.append(dict(t=time.perf_counter(), **cpu_state(), **self.gpu, cpu_s=process_seconds()))

    def __enter__(self):
        self.smi = None
        try:
            self.smi = subprocess.Popen(
                ["nvidia-smi", "-i", "0", f"--query-gpu={','.join(GPU_FIELDS)}", "--format=csv,noheader,nounits",
                 "-lms", str(int(self.interval * 1000))], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
            threading.Thread(target=self._gpu, daemon=True).start()
        except OSError:
            pass
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()
        if self.smi:
            self.smi.terminate()
            self.smi.wait()


def split_waves(steps, warmup_tokens, measured_tokens):
    """The benchmark alternates a warmup and a measured wave of known size."""
    waves, current, total, sizes = [], [], 0, (warmup_tokens, measured_tokens)
    for s in steps:
        current.append(s)
        total += s["events"]
        size = sizes[len(waves) % 2]
        if total > size:
            raise ValueError("Steps do not match the workload; did replies stop early?")
        if total == size:
            waves.append(current)
            current, total = [], 0
    if current or len(waves) % 2:
        raise ValueError("Incomplete wave in the step trace")
    return waves[1::2]


def describe(steps, samples):
    start, end = steps[0]["t"], steps[-1]["t"] + steps[-1]["step_ms"] / 1000
    out = dict(seconds=end - start)
    for name, group in (("decode", [s for s in steps if s["tokens"] == s["rows"]]),
                        ("prefill", [s for s in steps if s["tokens"] != s["rows"]])):
        out[name] = dict(steps=len(group), **{k: sum(s[k] for s in group) / max(1, len(group))
                                              for k in ("gap_ms", "host_ms", "launch_ms", "wait_ms")})
    out["gc_ms"] = sum(s["gc_ms"] for s in steps)
    out["compiles"] = sum(s.get("compiles", 0) for s in steps)
    window = [s for s in samples if start <= s["t"] <= end]
    for k in ("cpu_mhz", "cpu_c", "gpu_mhz", "mem_mhz", "gpu_w", "gpu_c"):
        values = [s[k] for s in window if s.get(k) is not None]
        out[k] = statistics.mean(values) if values else None
    n = max(1, len(window))
    for k, bits in (("power_cap", POWER_CAP), ("thermal", THERMAL), ("hw_slowdown", HARDWARE)):
        out[k] = sum(bool(s.get("reasons", 0) & bits) for s in window) / n
    out["busy"] = {}
    if len(window) > 1:
        a, b = window[0], window[-1]
        for key, used in b["cpu_s"].items():
            if key in a["cpu_s"]:
                share = (used - a["cpu_s"][key]) / (b["t"] - a["t"])
                out["busy"][key[0]] = out["busy"].get(key[0], 0) + share
    return out


def show(rows):
    f = lambda v, spec: "   -" if v is None else format(v, spec)
    print("\nAverage ms per step. gap = between steps, host = scheduling, launch = submitting GPU work, wait = waiting for GPU")
    print(f"{'server':>7} {'tok/s':>6} | {'decode':>6} {'gap':>5} {'host':>5} {'launch':>6} {'wait':>5} | "
          f"{'prompt':>6} {'gap':>5} {'host':>5} {'launch':>6} {'wait':>6} | {'gc_ms':>5} {'new kernels':>11} | {'cpuMHz':>6} {'cpuC':>4} "
          f"{'gpuMHz':>6} {'memMHz':>6} {'W':>4} {'gpuC':>4} {'pcap':>5} {'therm':>5} {'hw':>4} | CPU cores used")
    for r in rows:
        d, p = r["decode"], r["prefill"]
        print(f"{r['mode']:>7} {r['tps']:>6.0f} | {d['steps']:>6} {d['gap_ms']:>5.1f} {d['host_ms']:>5.1f} "
              f"{d['launch_ms']:>6.1f} {d['wait_ms']:>5.1f} | {p['steps']:>6} {p['gap_ms']:>5.1f} {p['host_ms']:>5.1f} "
              f"{p['launch_ms']:>6.1f} {p['wait_ms']:>6.1f} | {r['gc_ms']:>5.0f} {r['compiles']:>11} | {f(r['cpu_mhz'],'6.0f')} {f(r['cpu_c'],'4.0f')} "
              f"{f(r['gpu_mhz'],'6.0f')} {f(r['mem_mhz'],'6.0f')} {f(r['gpu_w'],'4.0f')} {f(r['gpu_c'],'4.0f')} "
              f"{r['power_cap']:>5.0%} {r['thermal']:>5.0%} {r['hw_slowdown']:>4.0%} | "
              + " ".join(f"{k}={v:.2f}" for k, v in sorted(r["busy"].items())))


def same_replies(first, second):
    """Share of requests with identical text in two runs of the same workload."""
    pairs = [(a.get("text_sha256"), b.get("text_sha256"))
             for x, y in zip(first, second) for a, b in zip(x["rows"], y["rows"])]
    return sum(a is not None and a == b for a, b in pairs) / max(1, len(pairs))


def compare_replies(reports):
    """`reports` lists (mode, runs). Batches differ from run to run, so FP16
    rounding changes some replies even without any change in settings."""
    for i, (mode, runs) in enumerate(reports):
        for other, other_runs in reports[i + 1:]:
            print(f"identical replies, {mode} vs {other}: {same_replies(runs, other_runs):.1%}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-path", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--order", nargs="+", choices=tuple(SERVERS), default=list(ORDER))
    p.add_argument("--requests", type=int, default=512)
    p.add_argument("--cap", type=int, default=128)
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--fp16-accumulation", default="all")
    p.add_argument("--stream-flush-ms", type=float, default=50.)
    a = p.parse_args()
    if a.output_dir.exists():
        p.error("Choose a new --output-dir")
    a.output_dir.mkdir(parents=True)
    print("CPU governor:", read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor") or "unknown",
          "| preference:", read("/sys/devices/system/cpu/cpu0/cpufreq/energy_performance_preference") or "unknown",
          "| laptop profile:", read("/sys/firmware/acpi/platform_profile") or "unknown",
          "| plugged in:", next((read(d / "online") for d in Path("/sys/class/power_supply").glob("*")
                                 if read(d / "type") == "Mains"), "unknown"), flush=True)
    rows, reports = [], []
    with Sampler() as sampler:
        for i, mode in enumerate(a.order):
            out = a.output_dir / f"{i}_{mode}"
            command = [sys.executable, "-m", "benchmarks.run_linux_high_concurrency_http",
                       "--model-path", str(a.model_path), "--engines", "isocline_complete",
                       "--concurrency", "256", "--length", "128", "--cap", str(a.cap),
                       "--requests", str(a.requests), "--repeats", str(a.repeats),
                       "--fp16-accumulation", a.fp16_accumulation, "--stream-flush-ms", str(a.stream_flush_ms),
                       "--output-dir", str(out), "--step-trace"]
            print(f"Run {i + 1} of {len(a.order)}: {mode}...", flush=True)
            with (a.output_dir / f"{i}_{mode}.log").open("w") as log:
                subprocess.run(command + SERVERS[mode],
                               cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            folder = out / "sweep_1" / "isocline_complete"
            try:
                runs = json.loads((folder / "report.json").read_text())["runs"]
                steps = [json.loads(x) for x in (folder / "steps.jsonl").read_text().splitlines()]
                waves = split_waves(steps, 256 * a.cap, a.requests * a.cap)
                if len(waves) != len(runs):
                    raise ValueError("Wave count differs from the benchmark report")
            except (OSError, ValueError, KeyError) as exc:
                print(f"  failed: {exc!r}; see {log.name}", flush=True)
                continue
            reports.append((mode, runs))
            for run, wave in zip(runs, waves):
                rows.append(dict(mode=mode, tps=run["summary"]["actual_output_tps"], **describe(wave, sampler.samples)))
    (a.output_dir / "waves.json").write_text(json.dumps(rows, indent=2))
    if rows:
        show(rows)
        for mode in dict.fromkeys(a.order):
            tps = [r["tps"] for r in rows if r["mode"] == mode]
            if tps:
                print(f"{mode:>7} average {statistics.mean(tps):.0f} tok/s, from {min(tps):.0f} to {max(tps):.0f}")
    compare_replies(reports)
    print(f"\nSaved to {a.output_dir / 'waves.json'}")


if __name__ == "__main__":
    main()
