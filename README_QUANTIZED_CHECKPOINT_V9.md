# Isocline Infer V9 — packed checkpoint export and direct loading

> Historical milestone notes. The current repository already includes these changes. Do not reapply the old patch-installation commands; original hash-bound installers are archived under `history/v2_pre_rebrand/patches/`.

This adds a Isocline Infer-specific packed Safetensors checkpoint format, not a
standard GPTQ/AWQ/Hugging Face checkpoint. V8's GPTQ algorithm is the same
block-diagonal experiment already validated. No kernels, scheduler, KV cache,
CUDA Graph runtime, or existing fp16/int8/int4/mixed loader paths are changed.

## Prerequisites
Installed V5/V7/V8 and adaptive INT8, group-64 SM86 profile JSON, original
Qwen checkpoint/config/tokenizer, CUDA development environment. Keep at least
2 GiB free disk space for the three default compressed exports plus logs.
Stop any running server during export/validation.

## Install and validate

From Isocline Infer root:
    python .\apply_quantized_checkpoint_v9.py --check
    python .\apply_quantized_checkpoint_v9.py
    python -m pytest tests/test_quantized_checkpoint.py -v
    python -u -m benchmarks.check_quantized_checkpoint

26 parameterized tests expected on CPU and CUDA. The export experiment
calibrates the original model once on V8's 32 prompts, exports three models,
and reloads each from its standalone output directory in reference and
adaptive mode. Checks all state tensor values/dtypes/shapes, tied embedding
alias, standalone tokenizer equivalence, and full model logits on V8's
20 holdout prompts. Reports export/conversion/reload times and GPU allocation.

Default output directories:
    checkpoints/isocline_infer_v9/activation_weighted
    checkpoints/isocline_infer_v9/gptq_block
    checkpoints/isocline_infer_v9/quality550
Optional:
    python -u -m benchmarks.check_quantized_checkpoint --modes maxabs_int4
    python -u -m benchmarks.check_quantized_checkpoint --output-root checkpoints/another_run

Each directory includes isocline_infer.safetensors (packed projections, FP16
embedding/head/norm/bias, FP32 scales), isocline_infer_checkpoint.json (format,
policy, dimensions, assets and weight SHA-256, calibration metadata) and
copied config/tokenizer assets. Tied LM head is persisted only once and
reconstructed as a shared Parameter. No original FP projection weights,
calibration Hessians, pickled Python objects or CUDA code are stored.
Safetensors plus SHA-256 detects accidental corruption; it is not a signature
or authenticity guarantee. Export refuses existing destinations; if partial
run, use a fresh output root or specify remaining modes. Do not overwrite
the original source model. Default group size 64 and FP16 only.

## Loading for normal serving

The server still uses its configured model_path for tokenizer/config. An
opt-in loader route reads packed checkpoint tensors directly from the
directory in ISOCLINE_INFER_QUANTIZED_CHECKPOINT, and validates the original
model assets match. Original FP weight files are not opened. For standalone
programmatic use, pass the exported directory as model_path and omit the
ISOCLINE_INFER_QUANTIZED_CHECKPOINT override.

    $env:ISOCLINE_INFER_WEIGHT_QUANTIZATION = "checkpoint"
    $env:ISOCLINE_INFER_QUANTIZED_CHECKPOINT = (Resolve-Path "checkpoints/isocline_infer_v9/gptq_block").Path
    $env:ISOCLINE_INFER_INT4_BACKEND = "adaptive"
    $env:ISOCLINE_INFER_INT8_BACKEND = "adaptive"
    $env:ISOCLINE_INFER_INT4_DISPATCH_PROFILE = "int4_dispatch_sm86_g64.json"
    python -u run_server.py --threads 4 --loop selector

To return to normal original loader:
    Remove-Item Env:ISOCLINE_INFER_QUANTIZED_CHECKPOINT -ErrorAction SilentlyContinue
    $env:ISOCLINE_INFER_WEIGHT_QUANTIZATION = "fp16"

No live server benchmark is part of this V9 patch; the next iteration will
run the regression suite and repeat serving comparisons with saved models.
Native kernel speed will be workload-dependent. Direct load includes SHA
verification and validation, so startup time is measured rather than assumed
to be faster. This first format supports V8 activation_weighted and gptq_block,
V7 quality550, and maxabs_int4. It is not a generic mixed-precision exporter.

Authoring environment checks: reconstructed V7 loader transform and
idempotence, divergence refusal, Python compilation and ZIP validity.
No installed PyTorch/CUDA in the authoring environment; run correctness
and actual full-model roundtrips on the target laptop.
