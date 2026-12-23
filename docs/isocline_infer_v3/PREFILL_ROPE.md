# Shared rotary coefficients and fused prefill KV append

Owner budget sweep 83f5b59: 39 tests passed. All new extended profiles
processed 100% of prompt tokens via native prefill. Two reversed trials,
scheduler output TPS:
| Profile | C64/256 | C128/512 |
|---|---|---|
| Original mixed prefill | 2124.1 / 2109.6 | 2013.0 / 1993.2 |
| Extended | 2240.6 / 2216.7 | 2084.6 / 2045.7 |
| 2x budget, chunk128 | 2559.6 / 2528.8 | 2152.9 / 2151.4 |
| 2x budget, chunk256 | 2614.4 / 2636.7 | 2143.1 / 2139.6 |
| 4x budget, chunk512 | 2780.7 / 2761.6 | skipped memory |
C64 best repeat speedup 1.309x; processed model-input tokens/s 8768 peak
(C128 peak 12513). Distinguish from generated output TPS and historical
16692.09 teacher-forced W8A8 decode TPS. At C128 extended/same-schedule
parity passed but speed gate failed; higher budgets drifted. C64 all
candidate cross-arm sequence parity failed. No production qualification.

## Next experiment

Each of 24 layers recalculates identical RoPE coefficients from the same
packed absolute position IDs, rotates Q/K using several PyTorch operators,
then index_copy_ writes physical K and V independently. Since the direct
prefill suffix consumes the cache, and any remaining small decode prefix
gathers from it, native prefill does not require a standalone rotated K
tensor. Use the original PyTorch coefficient calculation exactly once per
forward, then optionally fuse rotation and cache append into one Triton
kernel. Only Q is materialized. K is stored directly into the unique
trusted physical append slots, V is copied unmodified. Explicit FP16
rounding after each multiplication and FP16 final sum, disabled FMA.
Token-major projection strides are required. The experiment is eager only,
limited to guarded SM86 FP16 batches with native prefill metadata; pure
decode graphs and ordinary prefill fallback are unchanged. Forward-local
cos/sin views are cleared even on exception. No persistent cache or new
graph geometry.

Opt-in ISOCLINE_INFER_EXPERIMENTAL_PREFILL_ROPE=shared or fused. Benchmark
--prefill-rope-ablation with 64:256 and 128:512. Three arms hold the best
observed schedules fixed (C64 budget2048/chunk512, C128 budget2048/chunk128).
Only shared coefficients and fused rotation/write are changed. Reversed
sweeps, same natural output budgets, exact warm/measure and candidate/control
sequence parity, identical schedule signatures, repeat speed and latency
gates; no HTTP or production claim. Explicit proof compares shared batches
and fused per-layer calls to actual native prefill metadata activation.

GPU tests require exact Q, K, V on arbitrary distinct physical slots and
bitwise full attention parity for cold, small decode prefix and native
mixed prefix. Kernel compilation and GPU evidence pending owner run.
