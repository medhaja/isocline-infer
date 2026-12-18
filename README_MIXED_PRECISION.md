# Isocline Infer — mixed INT4/INT8 reference sensitivity experiment

> Historical milestone notes. The current repository already includes these changes. Do not reapply the old patch-installation commands; original hash-bound installers are archived under `history/v2_pre_rebrand/patches/`.

Requires the installed INT4 reference patch and its benchmarks/check_int4_model.py.
Extract from your Isocline Infer repo root. This additive patch creates three new Python
files and this README. No existing source is replaced; server and full-test defaults
are unchanged. The conversion is explicit, not yet wired into weight_loader or server.

PowerShell from Isocline Infer root:
```powershell
# Activate your existing Python/CUDA development environment first.
.\setup_cuda_env.ps1
$env:ISOCLINE_INFER_WEIGHT_QUANTIZATION = "fp16"
$env:ISOCLINE_INFER_INT8_BACKEND = "reference"
python -m pytest tests/test_mixed_quantization.py -v
cmd.exe /d /c "python -u -m benchmarks.check_mixed_precision --group-size 64 --budget-mib 550 2>&1" | Tee-Object -FilePath mixed_precision_sensitivity.log
```

Stop the existing GPU inference server first. The benchmark runs multiple sequential
checkpoint loads and may take several minutes. It disables unrelated native kernel
flags, calls the FP16 loader explicitly, and performs reference conversion. It compares
FP16, INT8, INT4, seven single projection promotions, and cumulative promotion
prefixes ranked by calibration KL benefit per added MiB. Among measured candidates
under 550 MiB persistent model memory (configurable), it chooses minimum calibration
KL and then evaluates that policy on a fixed independent 8-prompt holdout.
Selection is a heuristic, not an exhaustive or guaranteed optimum. The baseline
INT4 is also eligible, so the result may remain all-INT4. No quality guarantee is
made. Lower KL, lower NLL, higher cosine, and top-k overlap should all be considered.
Holdout is a small smoke test, not an independent large corpus or generation-quality
benchmark. Persistent allocation excludes KV cache, graph pools and server overhead.
Load peak is not bounded by the persistent budget. No inference speed claim is made.
Do not enable production mixed precision until quality and CUDA graph parity are verified.

This patch preserves FP32 scales, tied weights, untouched norms, bias, and reference
dequantization. The test suite checks CPU synthetic layout, exact reference parity,
memory accounting, invalid policy validation, and re-conversion rejection.

Local author validation: syntax and archive checks only. PyTorch/CUDA unavailable in
author environment; actual pytest and model evaluation must be run on the user's GPU.
