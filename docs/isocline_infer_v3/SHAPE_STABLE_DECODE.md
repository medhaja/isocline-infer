# V3 shape-stable decode and fused decode RoPE

## Owner graph coverage evidence (61f7ee2, 35 tests passed)

| Workload | Reference TPS (two sweeps) | Complete coverage TPS |
| --- | --- | --- |
| C64 / context256 | 2839.51, 2817.43 | 3465.40, 3480.69 |
| C128 / context512 | 2253.97, 2213.03 | 2410.55, 2409.26 |

Complete coverage removed all pure-decode graph fallbacks. C64 had
149 decode iterations, previously 114 captured; C128 had 120, previously
78. Pure fallback executor time disappeared (0.675 and 0.827–0.868 s
respectively). Peak C128 combined processed-token rate was 14009.90
tokens/s. These are actual scheduler output rates, not HTTP comparisons.

The complete candidate is **not qualified against the prior policy**:
C64 had two differing requests out of 96 (26/6912 token positions);
C128 had one differing request out of 192 (2/13824 positions). Both
repeated in reverse sweeps. At C64 the complete and relaxed candidates
matched each other exactly and complete was 14.3–15.5% faster. That
experimental pair does not establish parity against the original policy.
Padding and attention-route changes are hypotheses, not proven causes.

## New opt-in experiments

1. Preserve the reference 1.5x padding policy and the normal six-entry
   graph registry. For valid direct block-table batches rejected only by
   the row-bucket threshold, capture their exact eager row geometry in an
   independent auxiliary registry, only after a second sighting.
   Eager fallback remains unchanged if a shape is not admitted. At most
   four auxiliary captures at C64, two at C128 in this benchmark. No
   change to gathered small-row attention or ordinary graph admission.
   No extra dummy rows or physical cache allocation. Freeze auxiliary
   admission after the warmup, so timed replay cannot capture new shapes.
   The C64 workload previously repeated a rejected 20-row shape 12 times.
2. Extend the already tested fused prefill RoPE and physical KV write
   implementation to trusted ragged direct decode, including captured
   graphs. Calculate identical RoPE coefficients once per model forward,
   using the same PyTorch operation; keep the explicit FP16 rotation
   rounding and original V writes. The existing fused kernel accepts
   dynamic position IDs and stable graph-owned slot tensors. No change to
   QKV or MLP GEMM shape, logits or non-direct attention. Prefix, mixed,
   gathered, other cache types and non-ragged graph paths are unchanged.
   The flags must remain fixed over the graph registry's lifetime.

Flags default off: ISOCLINE_INFER_EXPERIMENTAL_EXACT_FALLBACK_GRAPHS=0..4,
ISOCLINE_INFER_EXPERIMENTAL_DECODE_ROPE=off|fused. No release profile
change. The auxiliary capacity is separate from the normal registry
capacity and reported separately; capture/replay totals include both.
Memory admission retains the existing conservative workspace margin;
measured peak memory and extra graph capture memory must be checked.
RoPE Python counters describe capture/eager execution, not graph replays.

## Benchmark

--shape-stable-ablation runs five arms in both orders, keeping the
best existing prefill chunk, token budget, prefill RoPE, workload and
batch schedule fixed:

- shape_reference: original coverage policy
- shape_exact: independent exact fallback graph registry
- shape_exact_rope: exact graphs plus fused decode RoPE
- shape_complete: full coverage control
- shape_complete_rope: full coverage plus fused decode RoPE

Test exact full logits and unchanged real KV under changing positions
and physical slots, including an auxiliary exact graph and ordinary
padded graph on a two-layer D64 Qwen fixture. All model-level sequence
parity, identical scheduling, two-sweep speed and latency requirements
remain in force. Complete coverage is still only an experiment even
if decode RoPE matches its output; compare both to the original policy.
No production promotion. Owner GPU verification pending.
