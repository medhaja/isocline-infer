# Isocline Infer V2-M5B — CUDA Graph speculative verification

> Historical milestone notes. The current repository already includes these changes. Do not reapply the old patch-installation commands; original hash-bound installers are archived under `history/v2_pre_rebrand/patches/`.

Requires M5A and the validated M4 cache paths. This is an additive offline
experiment: the normal engine, server scheduler and default behavior are
untouched.

M5A passed 15 tests, but 2/8 real workload comparisons diverged (mixed KV,
batch 4) and all runs were slower than ordinary graph decode. A copy-like
single-request case reduced target decode calls 21 -> 8, suggesting that
verification execution, rather than acceptance alone, is the bottleneck.

## Approach

Each speculative multi-token segment is expanded into causal query rows
without modifying its input IDs, positions, write slots or allocation.
For query j in a request with past length P, the row reads exactly
P+j+1 physical slots. Existing Isocline Infer attention writes all new Q/K/V
projections for the layer before reading those per-row histories.
Every row has one selected output. That makes the existing masked,
bucketed single-token CUDA Graph path applicable to a packed verification
step. No token can attend to a future proposal token or another request.

GraphSpeculativeExecutor inherits M5A's transaction, rollback, allocator,
prefix COW and greedy verification. Expansion is bounded to 32 packed
query rows and context width 512 (existing graph registry limits).
Longer/larger work retains the original causal eager fallback. Normal
single-token iterations remain unchanged. Metrics distinguish speculative
rounds replayed through CUDA graphs from fallback rounds.

This reduces attention-backend inconsistency between ordinary decode and
speculation, but FP16 projection/GEMM shape differences can still change
argmax. Never promise exact numerical parity just because masks are correct.

## Validation

    python -m pytest tests/test_speculative_core_m5a.py tests/test_speculative_gpu_m5a.py tests/test_speculative_graph_m5b.py -v
    python -u -m benchmarks.benchmark_speculative_graph_m5b

Tests check per-query causal slots, invalid metadata, ragged requests,
changing graph inputs, replay counts, rollback, mixed/INT8/FP16 GPU target,
end-to-end generation and >512 context fallback.

Benchmark reuses the exact M5A copy and natural prompts, FP16 target
weights, cache-specific controls, B=1/4, two repeats, same local Qwen assets.
Arms:
- baseline: no draft, ordinary greedy graph decoding
- graph4: 4 draft tokens, 2+ gram matches
- conservative2: at most 2 drafts, 3+ gram matches (static policy)

All arms warm their actual shape sequence before timed alternating-order
runs. Compare exact token IDs AND stop reasons; record first difference
and no speedup for mismatches or timed graph captures. Also record
acceptance, rollback, actual speculative graph route coverage, target
call count, memory and offline TPS. No HTTP serving or stochastic
sampling support claimed.

Run the experiment on your GPU; retain the existing production behavior
unless quality/performance is validated. There is no installer and no
new CUDA extension. Python syntax/archive checks passed locally; GPU
runtime and parity need validation.
