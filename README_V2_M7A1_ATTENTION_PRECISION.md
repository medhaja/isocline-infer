# Isocline Infer V2-M7A1: FP16 attention stability diagnostic

> Historical milestone notes. The current repository already includes these changes. Do not reapply the old patch-installation commands; original hash-bound installers are archived under `history/v2_pre_rebrand/patches/`.

M7A loaded Qwen2.5-1.5B but both native and reference packed-model output
appeared nonfinite and generation collapsed to token zero. Qwen2.5-3B passed.
A likely cause is computing the unscaled QK dot product in FP16, then
converting to FP32 only after an overflow. This remains a hypothesis until
diagnosed on the affected checkpoint.

This patch adds an opt-in reference FP32 attention mode:
  ISOCLINE_INFER_ATTENTION_PRECISION=fp32
Default is legacy (all established behavior unchanged).

FP32 mode casts Q/K to FP32 BEFORE contraction, uses FP32 score scaling,
masking, softmax and value accumulation, then casts output back to the
model's FP16 compute type. It preserves lower-right causality, GQA, FP16
weights and KV storage. Query tiling bounds grouped score workspace.
It takes precedence over M6 fused prefill and native decode dispatch to
make the diagnostic precision policy unambiguous. It does not clamp
large values, sanitize NaNs, change INT4 quantization, or guarantee that
FP16 projections/residuals themselves cannot overflow.
Use a fresh executor/worker after changing precision; CUDA Graphs capture
the branch once and cannot change it on replay.

## Run
    python apply_attention_precision_m7a1.py --check
    python apply_attention_precision_m7a1.py
    python -m pytest tests/test_attention_precision_m7a1.py -v
    python -u -m benchmarks.benchmark_attention_precision_m7a1

The diagnostic loads Qwen2.5-1.5B once in native streaming INT4. It compares
legacy and FP32 modes against reference dequantization on two prompts.
It records the first module with nonfinite output and, on the first bad
attention output, Q/K/V finiteness, raw FP32 QK magnitude and count beyond
FP16 output range. Nonfinite comparisons receive no argmax/top-five score.
Only if stable direct quality passes does it run actual packed generation
with eager and CUDA Graph logits paths, verifying finiteness before every
argmax, nondegeneration, exact eager/graph outputs and replay parity.
No performance claim is made by the repair test.

If both direct and packed quality gates pass, rerun the earlier M7A benchmark
with ISOCLINE_INFER_ATTENTION_PRECISION=fp32 for the 1.5B model only. Keep 3B on its
validated legacy path with the variable unset. If repair fails, the trace
will indicate whether projection, RoPE, MLP, residual, or attention math
requires investigation instead. Do not use a model with nonfinite logits
for real generation.

Upload v2_m7a1_tests.log, v2_m7a1_benchmark.log, v2_m7a1_summary.json.
