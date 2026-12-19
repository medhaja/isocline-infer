# V3-M1: profiling-driven baseline

## Purpose

Measure the current V2 runtime before introducing optimizations. This harness
does not modify engine code, serving defaults, kernels, quantization or model
assets. It creates a repeatable experimental workload using the existing paged
batch executor and validated release profile configuration.

## Workload

- Same model weights, profile flags, prompt token IDs, KV pool size and fixed
  request count in both eager and CUDA Graph modes. The only intentional
  execution change is enabling/disabling the batched graph registry.
- Deterministic synthetic valid token IDs (seed recorded); not a natural
  language quality or open-ended generation benchmark. Greedy autoregressive
  generation proceeds for exactly the requested number of decode steps,
  including after EOS. Each request emits one token from prefill plus the
  fixed decode steps.
- Default cases: batch 1 with 128 prompt tokens, batch 4 with 384 prompt
  tokens per request. Chunked prefill respects the profile's per-step token
  budget. Preflight checks request, context and KV block limits.
- Fresh executor and cache for each mode and case; same loaded model within
  each profile process. Default two warmups and three measured repeats.
  Requests are released and allocator invariants are checked after each run.
- Warmups include graph capture; measured graph decode must have zero new
  captures and exactly one greedy replay per decode step. A fallback,
  repeat-token mismatch or eager/graph token mismatch prevents qualified
  speedup reporting. The token digest is a parity check, not proof that all
  intermediate logits are finite or a complete model-quality evaluation.

## Timing and memory

The summary contains raw samples, medians, min/max, nearest-rank p95 (with
three repeats this is the maximum), prefill input-token throughput, and
decode throughput (decode rows only, excluding the initial prefill token).
Wall timing includes executor CPU work, synchronization and greedy token
transfer. CUDA-event spans bracket each entire phase, so may include host
submission gaps; they are **not** pure GPU active time. Neither rate is
HTTP/token-serving throughput or TTFT. PyTorch peak allocated/reserved memory
is reported; neither equals total physical GPU memory usage.

## Profiling

Timing for all cases and modes completes before profiling begins. Optional
separate eager-only prefill/decode traces of the first case capture CPU
activities and, if requested and available, CUDA activities. The trace tool
counts complete kernel events, aggregates elapsed kernel durations by name,
and computes the union of overlapping kernel intervals. Kernel-window
coverage is only the union divided by the first-to-last kernel window; it
is not SM occupancy, Tensor Core use, memory bandwidth, or GPU utilization
over the whole request. Some profilers/platforms may omit CUDA events; this
is recorded as a trace failure rather than invented GPU evidence. Use
`--trace cpu` explicitly if CUDA trace collection is unavailable.

PyTorch profiler: https://docs.pytorch.org/docs/stable/profiler.html

## Run on the RTX 3060

Use the existing Conda environment and CUDA/MSVC configuration. From the
repository root:

```powershell
python -m unittest discover -s tests -p test_v3_m1_baseline.py -v
python -u -m benchmarks.benchmark_v3_m1_baseline --profile small-fp16 --cases 1x128 4x384 --trace cuda --output-dir v3_m1_fp16
python -u -m benchmarks.benchmark_v3_m1_baseline --profile small-int4 --cases 1x128 4x384 --trace cuda --output-dir v3_m1_int4
```

Each command requires a fresh output directory. Preserve `summary.json` and
the two trace JSON files when present. Keep unsuccessful or unqualified runs
rather than reporting only successful trials. If CUDA tracing fails, preserve
the timing results and rerun with `--trace cpu` in a new output directory.

The 1.5B profile has a validated batch cap of one; use `--cases 1x128 1x384`
if exploring it later. The 3B profile retains its documented intermittent
startup limitation. The next milestone will use hardware counters (e.g.,
memory throughput, achieved occupancy and Tensor Core activity) where the
local toolchain and hardware permissions support them. No new performance
numbers or hardware-counter coverage are claimed by this patch alone.
