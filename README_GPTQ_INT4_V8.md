# Isocline Infer INT4 V8 — block-diagonal GPTQ-style calibration experiment

> Historical milestone notes. The current repository already includes these changes. Do not reapply the old patch-installation commands; original hash-bound installers are archived under `history/v2_pre_rebrand/patches/`.

Requires V5 native INT4 model integration, the existing activation-weighted
INT4 calibration module, V7 mixed precision modules/benchmark, and the
validated SM86 group-64 dispatch profile. The ZIP adds files only; no changes
to existing loader, server, scheduler, graph runtime, or CUDA kernels.

## Algorithm

1. Collect groupwise FP32 activation second moments X^T X / token count
   (the Hessian of the linear reconstruction objective up to a scalar factor).
2. Normalize each group for conditioning, damp its diagonal, compute the
   Cholesky factor of the inverse of the damped matrix.
3. Choose the better local quadratic reconstruction objective of the original
   max-abs and existing diagonal activation-weighted quantizers.
4. Fix the chosen scale and greedily round each column, compensating errors
   in subsequent columns of the same group using the inverse factor.
5. Accept compensated codes only when they reduce the measured undamped
   within-group quadratic objective. Store the same signed nibble layout,
   FP32 scales, [-7,7] codes and zero padding as the current reference.

This is a **GPTQ-style block-diagonal approximation**, not full GPTQ:
off-diagonal correlations *within* each group are retained; correlations
across groups and sequential layer recalibration are intentionally omitted.
Calibration uses original FP16 activations throughout. Optimizing local
reconstruction is not a guarantee of improving end-to-end quality.

The patch is an offline experiment, not a new server loader mode or checkpoint
exporter. The runtime still uses existing INT4 reference / adaptive kernels,
with no additional calibration buffers in the model.

## Validation

From your Isocline Infer root, with the existing CUDA environment initialized and
no competing server:

    python -m pytest tests/test_int4_gptq.py -v
    python -u -m benchmarks.check_gptq_int4

27 parameterized tests expected (CPU and CUDA on the intended laptop).
They check grouped covariance including padding, local reconstruction relative
to both baselines, rank-deficient and all-zero activations, invalid statistics,
model conversion and cleanup, native CUDA parity and CUDA Graph replay.

The quality benchmark compares FP16, INT8, max-abs INT4, activation-weighted
INT4, GPTQ-style INT4, and quality550 mixed precision on 20 fresh hand-written
holdout prompts. Calibration uses 32 distinct hand-written prompts and reports
actual token counts. It reports FP16-relative KL, NLL, cosine, last-token
top-1/top-5, persistent GPU allocation, and conversion timings. The GPTQ
variant additionally checks same packed buffer data pointers and full model
reference/native parity. The small corpus is only a smoke test; there is no
quality pass threshold and no speedup claim. Run larger independent text
benchmarks before choosing a production quantizer.

The default output-row chunk is 1024; use --row-chunk 256 if memory pressure
is observed (slower). The full-model calibration/conversion may take several
minutes or longer on the RTX 3060 Laptop GPU. Progress lines appear during
GPTQ conversion. Do not run other GPU workloads alongside it.

Authoring checks: Python source compilation, independent numerical check of
inverse-factor compensation and guarded reconstruction, and archive integrity.
PyTorch/CUDA correctness and actual model-quality results must be validated
on the target laptop; the authoring environment has no PyTorch or GPU.
