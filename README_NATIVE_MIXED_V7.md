# Isocline Infer V7 — native performance-aware mixed precision experiments

> Historical milestone notes. The current repository already includes these changes. Do not reapply the old patch-installation commands; original hash-bound installers are archived under `history/v2_pre_rebrand/patches/`.

Prerequisites: V5 loader, INT8 adaptive patch, reference mixed quantizer,
V6 serving runner, and native INT4 profile JSON group 64. No changes to
existing kernels, quantization layouts, or graph/scheduler implementation.
Installer adds the opt-in `ISOCLINE_INFER_WEIGHT_QUANTIZATION=mixed` loader route.
Existing FP16/INT8/INT4 paths remain unchanged. Mixed presets:

- down8: all INT4 except MLP down INT8 (144 INT4, 24 INT8).
- quality550: Q, MLP up/down INT8; others INT4 (96 INT4, 72 INT8).
  Previously selected under a 550 MiB persistent model budget by the
  reference sensitivity experiment. This is not a guarantee of quality.
- downfp16: all INT4 except MLP down FP16 (144 INT4, 24 FP16).
  Chosen as a performance/quality hypothesis for large batches.
  It has not been timed in serving yet.

The actual INT8 adaptive modules still use the existing reference fallback
for unsupported shapes/M>64; native module counts do not establish all
forwards were native. Native INT4 retains V5 fallback. Mixed activation
preloads extensions at startup and wraps reference-packed tensors without
requantization or persistent floating copies.

Run from Isocline Infer root (stop existing server first):
```powershell
python .\apply_native_mixed_v7.py --check
python .\apply_native_mixed_v7.py
python -m unittest discover -s tests -p test_native_mixed_policy.py -v
cmd.exe /d /c "python -m pytest tests/test_native_mixed_model.py -v 2>&1" | Tee-Object -FilePath native_mixed_v7_tests.log
cmd.exe /d /c "python -u -m benchmarks.check_native_mixed_model 2>&1" | Tee-Object -FilePath native_mixed_v7_quality.log
python -u -m benchmarks.benchmark_mixed_serving --repeats 1
```
Stop on any nonzero exit code; four offline tests, eight PyTest cases and three
real checkpoint parity comparisons expected. Quality benchmark compares the
same packed model before/after native activation against the previous natural
language calibration and holdout prompts and reports KL/NLL/top1 agreement
against FP16. It has a native-reference parity gate, not a task-quality gate.
Same old holdout set was used previously; use a larger new independent set
before general claims. V7 serving reuses V6 configuration and workload.
No quality or speed improvement is claimed until actual results.

Upload tests and quality logs and the generated mixed_serving_ab_v7.zip.
The installer retains weight_loader.py.before_native_mixed_v7. Rollback by
setting weight_quantization=fp16 and restarting; never overwrite newer edits.
Offline policy/installer tests, reconstructed real-loader edit/idempotence,
Python syntax and ZIP integrity verified in authoring workspace. CUDA/model
inference and actual serving remain to be validated on your laptop.
