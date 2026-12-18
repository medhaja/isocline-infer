# Isocline Infer: INT4 scale calibration reference experiment

> Historical milestone notes. The current repository already includes these changes. Do not reapply the old patch-installation commands; original hash-bound installers are archived under `history/v2_pre_rebrand/patches/`.

Additive patch; requires prior INT4 reference and mixed-precision reference patches.
No loader/server defaults or existing files are modified. This is a practical
diagonal activation-weighted reconstruction approach, not AWQ or GPTQ reproduction.
We retain signed nibble [-7,7], FP32 scales, group size and buffer layout. We search
clipping ratios and one least-squares refinement per ratio; the original max-abs
scale is included so the selected per-group proxy objective cannot worsen in exact
arithmetic. An objective improvement need not translate to better downstream logits.

From Isocline Infer root, stop the running GPU server, extract, then:
```powershell
# Activate your existing Python/CUDA development environment first.
.\setup_cuda_env.ps1
$env:ISOCLINE_INFER_WEIGHT_QUANTIZATION = "fp16"
$env:ISOCLINE_INFER_INT8_BACKEND = "reference"
python -m pytest tests/test_int4_calibration.py -v
cmd.exe /d /c "python -u -m benchmarks.check_calibrated_int4 --group-size 64 2>&1" | Tee-Object -FilePath int4_calibrated_model.log
```

The experiment separately reports 8 previous evaluation sentences and 10 fresh
evaluation sentences. The activation calibration uses 24 different hand-written
sentences. This is still a small smoke test rather than representative model quality
or perplexity on a standard large dataset. Do not tune and then claim the repeated
evaluation is independent. The reference backend unpacks weights on every call; no
speed claim. This experiment may run for several minutes; all checkpoints are loaded
sequentially. Calibration tensors are not kept in the final model; GPU peak may be
higher during scale search than ordinary loading. No native compilation needed for
the experiment, though the existing project may need its usual environment setup.
Author validation: Python syntax and archive integrity only; PyTorch/CUDA execution
must be checked on your machine.
