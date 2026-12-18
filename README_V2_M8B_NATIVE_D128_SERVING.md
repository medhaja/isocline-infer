# Isocline Infer V2 M8B — D128 audited HTTP serving

> Historical milestone notes. The current repository already includes these changes. Do not reapply the old patch-installation commands; original hash-bound installers are archived under `history/v2_pre_rebrand/patches/`.

M8A built successfully; 53 tests passed. All 16 microbench geometries passed
and 1.5B passed all four real-model fixed-history comparisons. 3B failed
exact top1 at two long-context cases; it is intentionally excluded from
this promotion trial. No production file/default is changed by this patch.

## Two comparable arms
Qwen2.5-1.5B-Instruct with native streaming W4A16 G64 weights, FP16 KV,
FP32 attention, reference prefill, 384 blocks, four maximum running
requests, prefix cache disabled, 2048 graph limit. The only precision/kernel
difference is ISOCLINE_INFER_NATIVE_PAGED_ATTENTION_D128=0 vs 1. The benchmark
uses a bounded 16-entry graph registry to fit the varied graph shapes;
this is not a production default. Each arm runs in a fresh localhost-only
child server; parent refuses to use an occupied port and stops only the
child it starts. All user ISOCLINE_INFER_* variables are removed from the child
environment before applying the controlled settings.

## Workloads and quality
Original short C1, long C1, long C4; four held-out cases (short C4,
~800-token mid C1, ~1180-token long C4, mixed-context C4). Held-out prompt
repetitions are selected with actual tokenizer lengths, and every workload
is checked against the fixed block budget. Temperature 0, max 16 output
tokens. Warmup and capture-containing waves are excluded from timing.
All responses including warmups and excluded waves must agree exactly.

This benchmark's local-only audit extension records the actual server
token IDs before response completion, joins them by X-Request-ID, and
checks HTTP text, usage and finish reason alongside exact token IDs.
It also verifies every replayed graph key against capture-time host
dispatch counts: M7B runs 2 warmup forwards plus 1 capture forward, each
with 28 layers, so exactly 84 native dispatches are required for each
native graph (0 for the reference). This is capture proof; graph replay
counts are separately measured. Eager fallback dispatches are not
reported as native graph replays. The audit endpoint exists only in the
benchmark-local app and is not added to the normal serving API.

Per-case comparisons require exact output parity over all attempts,
matching finite-logit preflight generated tokens, completed capture-free
trials, full 16-token budgets, actual native graph replays, and required
long/mid bucket use for uniform-width long/mid cases. Output divergence
is recorded including first differing token index. Noncomparable cases
get no credited speedup. HTTP throughput and first-visible-text TTFT
include API/queue/prefill overhead; life-of-process allocated/reserved
GPU memory peaks include startup and graph capture.

The default final diagnostic runs a fresh 512-token reference arm on the
original long C4 workload to investigate M7B's earlier divergence using
exact IDs. It does not participate in the native-vs-reference 2048 gate.
The previous issue may persist or not reproduce under different
admission timings. No automatic promotion even if all cases pass.
A single run with two waves per case is not proof of universal parity.

## Run
Additive patch; no apply script or additional CUDA compilation required.
Requires existing M7B and M8A installed and the native D128 extension
already built. Run from repository root with isocline_infer environment.

    python -m pytest tests/test_d128_serving_m8b.py tests/test_native_d128_m8a.py -v
    python -u -m benchmarks.benchmark_native_d128_serving_m8b

Use --skip-512-diagnostic for the shorter two-arm run. Use --reverse-arms
and a new --output-dir for an independently ordered repeat. Existing
output dirs are deliberately not overwritten. The summary is written
after each completed arm and on errors for partial evidence, while each
arm has its own server.log, environment.json, preflight.json and results.json.

Upload v2_m8b_tests.log, v2_m8b_benchmark.log and v2_m8b_summary.json.
On child startup failure include the corresponding v2_m8b_runs/<arm>/server.log.
