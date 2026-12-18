# Isocline Infer V2 M8A — Native FP32-accumulating D128 paged decode attention

> Historical milestone notes. The current repository already includes these changes. Do not reapply the old patch-installation commands; original hash-bound installers are archived under `history/v2_pre_rebrand/patches/`.

M7B validated long context CUDA graphs in five of six HTTP comparisons.
1.5B at concurrent four requests produced one different response under the
2048 graph limit. M8A does not claim to fix that issue: it adds an independently
gated native decode implementation and same-history quality diagnostics.

## Kernel
New standalone JIT extension: isocline_infer_native_paged_attention_d128.
One CUDA CTA/request/query head/64-position partition; four warps perform
FP32 dot products and online softmax with FP32 value accumulation. A second
warp kernel merges unnormalized partials using a common maximum. FP16 output
only at the final conversion. Direct noncontiguous physical KV slot reads,
no full KV gather or explicit repeated KV heads. Padded slots are never
dereferenced. Invalid *valid* slot indices, nonfinite scores/values and
fully masked rows yield NaN instead of hiding numerical problems.
Supports GQA head_dim=128, FP16 dense KV, rows 1..32, width 1..2048.
Does not change or rebuild D64 V1/V2, INT8/INT4 KV, RoPE or prefill kernels.
It is deliberately experimental; the relative performance is unknown until
measured, and GQA heads currently read the same KV independently.

## Opt-in
    ISOCLINE_INFER_ATTENTION_PRECISION=fp32
    ISOCLINE_INFER_NATIVE_PAGED_ATTENTION_D128=1
    ISOCLINE_INFER_KV_CACHE_DTYPE=fp16

The new dispatch is only possible under FP32 attention policy; legacy
attention and old native flags retain their existing interpretation.
The extension's preload is explicit. At CUDA Graph capture it must already
be loaded. A change of attention policy or native flag requires a fresh
executor/worker; existing graphs retain their captured implementation.
Single-request eager decode without vectorized metadata uses its existing
reference route. Graph decode can exercise D128 even at batch size one.
Compressed cache formats and unsupported metadata use established fallback.

## Validation
- Build the new CUDA extension (independent JIT name).
- Synthetic kernel tests: GQA ratios, noncontiguous q, ragged masks, invalid
  masked slots, nonfinite input, overflow-resistant FP32 accumulation, widths
  through 2048, CUDA Graph replay after changing device metadata.
- Native dispatch gate checks CPU, precision mode and compressed fallback.
- Real synthetic model checks D128 dispatch in long padded graph, repeat
  parity, allocator invariants, close reference logits and greedy agreement.
- Microbenchmark 16 geometry/width combinations comparing direct native
  attention with FP32 vectorized gather-based reference using CUDA events.
  A raw correctness gate precedes model benchmarks.
- Real INT4 Qwen2.5 1.5B and 3B fixed-batch model testing with reference
  and D128 graphs separately. Both use FP32 attention for an apples-to-apples
  test (3B's previously tested legacy precision remains unchanged in normal
  serving). Same reference-generated token histories are fed to all variants,
  with EOS ignored solely for fixed-length diagnostics. Checks full-vocabulary
  finite logits, per-row relative RMSE <=2%, exact top1 across all rows/steps,
  top5 overlap >=80%. Captures excluded from timed trials; native dispatch
  counts prove actual kernel capture, graph counters prove replay. Decode TPS
  measures fixed-history offline executor calls, not HTTP serving.
- One additional reference eager long-B4 trace per model against the same
  FP32 graph trajectory. A first mismatch includes the step, request row,
  reference top1 margin and error. Fixed-batch results may not reproduce
  HTTP scheduling-dependent differences. Do not promote if quality fails.
- No throughput claim until GPU build, tests and measured gates pass.

## Install from repository root
    python apply_native_d128_m8a.py --check
    python apply_native_d128_m8a.py
    python -u -m isocline_infer.kernels.native_paged_attention_d128
    python -m pytest tests/test_native_d128_m8a.py tests/test_attention_precision_m7a1.py tests/test_long_graph_m7b.py -v
    python -u -m benchmarks.benchmark_native_d128_m8a

The benchmark runs both locally downloaded model checkpoints by default.
Use --models models/qwen-1.5b for a quicker single-model trial, or
--micro-only to run the raw-kernel benchmark without loading models.
The guarded installer refuses unknown versions of the two modified Python
modules before writing anything. New kernel files are separate additions.

Upload v2_m8a_build.log, v2_m8a_tests.log, v2_m8a_benchmark.log and
v2_m8a_summary.json. If build fails, upload just the build log first.
