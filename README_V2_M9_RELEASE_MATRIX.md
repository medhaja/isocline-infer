# Isocline Infer V2 M9 — full regression and release benchmark matrix

> Historical milestone notes. The current repository already includes these changes. Do not reapply the old patch-installation commands; original hash-bound installers are archived under `history/v2_pre_rebrand/patches/`.

M8B: 32 tests passed, six of seven 1.5B native HTTP cases preserved exact
token histories. The original concurrent long workload showed repeated
reference-backend drift, and native short/mixed workloads regressed.
D128 remains experimental and disabled by default. No production source
or default is modified by this additive validation patch.

## 1. Entire regression
Run the whole tests directory with the prior ISOCLINE_INFER_* environment
flags removed from the test subprocess only. The pytest console report,
JUnit XML and summarized pass/fail/skip counts are saved. The benchmark
refuses to begin without a passing regression summary. JUnit counts can
represent subtests differently from the console; keep both logs.

## 2. Combined weight + KV quality smoke
The previous M4C original/holdout smoke tests used FP16 weights.
M9 repeats the two suites with one adaptive G64 INT4 model, reference FP16
KV versus native INT8 G32 and native mixed K8G8/V4A16 (same weights and
teacher-forced histories). All logits must remain finite. Same original
gates: maximum relative raw logit RMSE <=12%, top-1 >=90% and top-5
inclusion >=95%. Both suites required. This is a small regression smoke
test, not broad model-task accuracy evaluation.

M4C's original quality JSON is read from v2_m4c_quality_summary.json
and validated before running M9's new combined quality. If its location
differs, pass --m4c-quality /path/to/v2_m4c_quality_summary.json.

## 3. 0.5B HTTP fixed32 matrix (same V10/V1 workload)
128 requests, concurrency 32, 32 max output tokens, arrivals 0.06s,
1024 blocks, prefix cache on, legacy attention, 512 graph context limit,
native fused norm/MLP paths, reference prefill. The V10 harness starts
a fresh process per trial and includes cold graph captures. No D128,
speculation, or tensor-tiled profile overlay. Two trials per profile,
reversed order on the second trial, five-second cooldown by default.

Profiles:
- FP16 weights + FP16 KV
- adaptive INT8 weights + FP16 KV
- adaptive INT4 weights + FP16 KV
- adaptive INT4 weights + native INT8 G32 KV
- adaptive INT4 weights + native mixed K8G8/V4A16 KV
- GPTQ-style packed INT4 + FP16 KV (included if locally exported V9
  checkpoint at checkpoints/isocline_infer_v9/gptq_block is present; omission
  explicitly recorded otherwise)

Actual token counts, streaming first-text TTFT, p50/p95 completion,
allocation/reservation, KV physical memory, graph usage and cache idle
ownership are checked through the existing release benchmark. FP16 KV:
192 MiB, INT8 G32: 108 MiB, mixed K8G8/V4A16: 96 MiB (1024 blocks plus
the existing graph scratch convention). Comparisons require full 4096
output budgets in all expected trials. A failed combined KV smoke gate
withholds credited speedups for that candidate despite retaining raw
timings. Across differing weights, throughput comparisons do not prove
quality equivalence.

## 4. Larger-model HTTP checks
- 1.5B: streaming INT4 weights, FP16 KV, FP32 attention, conservative
  graph limit 512, no D128. M8B exact-ID audit, original short/long and
  held-out short/mixed workloads, cap 16, 1/4 concurrent clients. This
  is a bounded release candidate, not a guarantee of repeat determinism.
- 3B: streaming INT4 weights, FP16 KV, previously validated legacy
  attention, graph limit 2048, no D128. M7B finite-logit preflight and
  HTTP text/usage/finish-repeat validation; unlike 1.5B, HTTP token IDs
  are not audited (preflight IDs are available). Cap 16, 1/4 concurrent
  clients. 2048 is an opt-in benchmark profile, not a global default.

Larger models use reference prefill, 384 blocks and prefix caching off.
Their results are not the same workload as the 0.5B saturation runs;
do not rank models as if those throughputs were directly comparable.
A difference between reference repeat outputs remains visible and
disqualifies that workload's repeat-parity timing claim. No auto-promotion
of kernels or release tag. Actual HTTP server runs are local only.

## Installation
Additive ZIP, no apply script and no new CUDA extension build.
Requires all prior patches, local checkpoints and the known G64 profile.

    python -u -m benchmarks.run_v2_m9_regression
    python -u -m benchmarks.benchmark_release_matrix_m9

Benchmark may take several minutes after full tests. For a smoke run
use --repeats 1; for separate sections use --section small or --section
large and unique --output-dir / --output names. Existing output folders
are not overwritten. A full release result uses both sections and two
trials. Partial evidence is written after each completed profile or arm.

Upload:
- v2_m9_tests.log
- v2_m9_regression_summary.json
- v2_m9_benchmark.log
- v2_m9_summary.json

If tests fail, send the test log and regression summary first; do not
benchmark until regression has passed. If benchmark fails after startup,
send the matching server.log in v2_m9_runs and/or
v2_m9_runs/small/combined_cache_quality.log. Detailed per-run metrics and
the new combined quality JSON are retained in v2_m9_runs.
