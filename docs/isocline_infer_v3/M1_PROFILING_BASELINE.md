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

## Owner-run V3-M1 results (2026-12-19)

Measured runtime commit: `94e28b665d14e4f5d7814f120847be59e4d00302`.
Windows, RTX 3060 Laptop GPU (30 SMs, 6 GB), PyTorch 2.15.0+cu132,
CUDA 13.2. Two warmups, three measured repeats, 16 decode steps.
Both supplied summary reports were complete and qualified, with no
errors or missing CUDA kernel activity. Within each profile/case the
repeat and eager/graph token digests matched, with exactly 16 greedy
replays and zero new captures in every measured graph decode.

| Profile | Batch x prompt | Eager decode TPS | Graph decode TPS | Graph/eager | Graph peak allocated MiB | Graph peak reserved MiB |
|---|---|---:|---:|---:|---:|---:|
| FP16 | 1x128 | 7.06 | 121.11 | 17.14x | 1156.37 | 1232 |
| FP16 | 4x384 | 29.63 | 343.30 | 11.59x | 1162.58 | 1234 |
| INT4 | 1x128 | 7.45 | 142.06 | 19.07x | 654.68 | 1008 |
| INT4 | 4x384 | 25.23 | 306.36 | 12.14x | 656.31 | 1010 |

TPS excludes the initial prefill token; this is direct executor decode,
not end-to-end HTTP serving. FP16 and INT4 token digests differ, as
expected for distinct precision paths; only within-profile parity was
required. INT4 graph decode was 17.3% faster than FP16 at batch 1 and
10.8% slower at batch 4, with about 43.5% lower median peak allocated
memory at batch 4. These are workload-specific observations.

| Profile | Batch x prompt | Eager prefill wall ms | Graph prefill wall ms |
|---|---|---:|---:|
| FP16 | 1x128 | 140.19 | 171.77 |
| FP16 | 4x384 | 1521.24 | 1512.68 |
| INT4 | 1x128 | 137.10 | 149.03 |
| INT4 | 4x384 | 1627.67 | 1616.31 |

The separate eager traces for 1x128 captured 1,181 FP16 prefill and
17,360 FP16 decode kernel events, and 1,157 INT4 prefill and 16,976
INT4 decode kernel events. Dominant INT4 eager prefill kernel:
`w4a16_wmma` (168 calls; 70.58 ms summed duration; 75.6% of recorded
kernel duration). Dominant INT4 eager decode families: cuBLAS GEMV
(16 calls; 163.49 ms; 43.7%) and native `w4a16_gemv` (2,688 calls;
132.50 ms; 35.4%). The remaining dense LM head is a candidate for the
cuBLAS GEMV hotspot, but module-level attribution is not proven.
These are profiler-perturbed eager traces, not warmed graph timings;
kernel-window coverage must not be interpreted as GPU utilization,
SM occupancy or hardware bandwidth.

SHA-256 of the supplied JSON reports (original raw files retained by
the owner; these tables are transcribed summaries, not raw archives):

- FP16: `d8feb605db201633353727a6b5574cb2f1a7d83e2f8dc57656962c5c690a8048`
- INT4: `fbc90f6c96cb2cb7fa8e0efc73565763dcfb316567fc0520bb5bd64dc2473f72`

Next: profile exact GEMV/GEMM shapes and dense LM-head behavior, with hardware
counters if Nsight Compute and the local GPU performance-counter permission
are available. Do not infer the bottleneck from kernel-event duration alone;
verify memory/compute throughput, occupancy and launch characteristics.
