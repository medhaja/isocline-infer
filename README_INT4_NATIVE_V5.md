# Isocline Infer INT4 V5 — native model integration (opt-in)

> Historical milestone notes. The current repository already includes these changes. Do not reapply the old patch-installation commands; original hash-bound installers are archived under `history/v2_pre_rebrand/patches/`.

Prerequisites: reference INT4 loader patch applied, V1–V4 native kernels
installed, V4 GPU tests passed, and the measured V4 profile JSON in the repo
root (`int4_dispatch_sm86_g64.json`). Target RTX 3060 Laptop SM86, Windows,
PyTorch 2.15.0+cu132. V5 does not replace any of the kernels or quantizers.

V5 adds a model dispatch policy and a NativeInt4Linear subclass. The loader
integrates it through a guarded, idempotent source edit. Existing FP16 and
INT8 modes are unchanged; INT4 defaults to reference. Native adaptive uses
the same signed nibble codes and FP32 scales as reference INT4 and does not
allocate persistent dequantized weights. The original packed tensors are
reused, including bias; embedding/head and cache remain unchanged.

Profile matches use the validated exact-shape V4 choices. For unprofiled
shapes/bias combinations (e.g. biasless o_proj) V5 uses V1 for 0–2 rows,
V3 auto for 3–64 rows, and V2 for >64 rows. Misaligned contiguous views use
V1; noncontiguous x is materialized as a contiguous activation (not weights).
This fallback policy is a heuristic, not an empirically tuned result.
CUDA FP16 and matching profile group size/GPU/PyTorch are required in adaptive
mode. Preload all three extensions serially before any graph capture.

## Installation and standalone checks

Stop existing server. Extract this ZIP into Isocline Infer root, then run:

```powershell
# Activate your existing Python/CUDA development environment first.
.\setup_cuda_env.ps1
$env:TORCH_CUDA_ARCH_LIST = "8.6"
$env:MAX_JOBS = "2"
$env:ISOCLINE_INFER_INT4_GROUP_SIZE = "64"
$env:ISOCLINE_INFER_INT4_DISPATCH_PROFILE = "$PWD\int4_dispatch_sm86_g64.json"
$env:ISOCLINE_INFER_INT4_BACKEND = "reference"
$env:ISOCLINE_INFER_INT8_BACKEND = "reference"
$env:ISOCLINE_INFER_WEIGHT_QUANTIZATION = "fp16"
python .\apply_int4_native_v5.py --check
python .\apply_int4_native_v5.py
python -m unittest discover -s tests -p test_int4_v5_offline.py -v
cmd.exe /d /c "python -m pytest tests/test_int4_native_model.py -v 2>&1" | Tee-Object -FilePath int4_native_v5_tests.log
cmd.exe /d /c "python -u -m benchmarks.check_int4_native_model --profile int4_dispatch_sm86_g64.json 2>&1" | Tee-Object -FilePath int4_native_v5_model.log
```

Check the exit status of each command; stop after any nonzero exit. If model
path differs from ServerConfig().model_path, add --model-path PATH.
Expected 7 stdlib offline tests, 18 pytest cases (5 CPU + 13 GPU),
nine real checkpoint parity cases. No skips expected on your laptop.
The real model checker loads INT4 reference once, checks the full model
forward and cached decode, upgrades the same model in place, confirms all
state tensor pointers, shapes and dtypes remain identical, then compares
native logits and synchronized eager timings. Gate is relative logit RMSE
<= 0.02 and minimum cosine >= .999 for every case, with top1 agreement
reported separately. This is not a quality benchmark versus FP16.

## Full regression (after targeted parity tests pass)

Leave default flags in reference/FP16 mode and run the full suite:
```powershell
cmd.exe /d /c "python -m pytest tests -q 2>&1" | Tee-Object -FilePath int4_native_v5_regression.log
```
No full native serving claim until running end-to-end tests with native mode.

## Enable server at a later stage, after validation

With the correct profile path set, configure:
```powershell
$env:ISOCLINE_INFER_WEIGHT_QUANTIZATION = "int4"
$env:ISOCLINE_INFER_INT4_BACKEND = "adaptive"
$env:ISOCLINE_INFER_INT4_GROUP_SIZE = "64"
```
Then start your existing server command. Loader should log adaptive modules
168/168 for the 24-layer Qwen2.5-0.5B model. Roll back to reference mode by
setting ISOCLINE_INFER_INT4_BACKEND=reference or ISOCLINE_INFER_WEIGHT_QUANTIZATION=fp16;
no source removal required. In case you need to undo the loader edit, the
installer saves isocline_infer/models/weight_loader.py.before_int4_native_v5;
restore it manually only after stopping the server. Do not overwrite newer
loader edits accidentally.

V5 validation on authoring host: stdlib policy/installer tests passed, Python
syntax checked, guarded installation/backup/idempotence checked against a
reconstructed real loader from prior INT8 and INT4 reference patches. Target
PyTorch/CUDA unavailable here, so GPU tests/model benchmark remain unexecuted
until you run them. No measured V5 performance or memory savings claimed yet.
