# Isocline Infer opt-in adaptive INT8 dispatcher

> Historical milestone notes. The current repository already includes these changes. Do not reapply the old patch-installation commands; original hash-bound installers are archived under `history/v2_pre_rebrand/patches/`.

This patch preserves the original checkpoint loader, decoder, attention, MLP, V1/V2/V3 sources and FP16 default. It uses the prior INT8 reference module and its existing weight format. A guarded source patch adds a backend flag to Int8Linear and startup model conversion. No compiled weights are changed.

Policy measured on RTX 3060 Laptop GPU (SM86, 30 SMs). Other GPUs, CPU, unsupported dtype/layout/shape, and M beyond 64 use the reference backend. For intermediate M values, the next larger measured bucket is used (heuristic). For narrow K/V at small M, prefer V1 because benchmark timings varied. Explicit V3 split counts may clamp to available K tiles. The policy is not hardware autodetection for other GPUs. CUDA Graphs select based on shape at capture time; rebuild graphs when changing modes.

## Apply

Extract ZIP into repo root. Stop any running server. Run the environment setup script that passed your last regression (e.g. setup_cuda_env.ps1). Use FP16/default reference configuration while running normal regression.

```powershell
python apply_int8_adaptive.py --check
python apply_int8_adaptive.py
$env:ISOCLINE_INFER_WEIGHT_QUANTIZATION = "fp16"
$env:ISOCLINE_INFER_INT8_BACKEND = "reference"
python -m pytest tests/test_int8_adaptive_dispatch.py -v
python -m pytest tests -q
```

The guarded patch checks exact source anchors before writing and saves a backup as isocline_infer/models/quantization.py.before_adaptive. It will refuse rather than overwrite unfamiliar source. On the supported GPU: 90 new test cases (19 policy, 2 CPU tests, 64 GPU parity, 4 graph, 1 rank/layout), expected cumulative test count 854 if all 764 existing and 90 new tests pass. Full regression must run in FP16 because the original FP16 precision/parameter-count tests are mode-specific.

## Model-level comparison (standalone eager forward, not HTTP)

```powershell
cmd.exe /d /c "python -u -m benchmarks.check_int8_adaptive_model 2>&1" | Tee-Object -FilePath int8_adaptive_model.log
```

Three model configurations loaded sequentially: FP16, INT8 reference, INT8 adaptive. Fixed random token IDs, CUDA event latency (eager whole forward; includes possible launch gaps), allocated and peak memory, and native vs reference logit metrics. Uses default ServerConfig model path or --model-path. No next-token loop/cache/HTTP metrics; report actual latency separately. No quality claim from random-token tests. Native vs reference projection tests use the same quantized weights; all modes report finite logits.

## Optional server A/B (after tests and model comparison pass)

Use your existing verified server launcher, unchanged graph and scheduler configuration, and a fresh server for each mode. For FP16 control use ISOCLINE_INFER_WEIGHT_QUANTIZATION=fp16. For reference INT8 set that variable to int8 and ISOCLINE_INFER_INT8_BACKEND=reference. For adaptive set both:

```powershell
$env:ISOCLINE_INFER_WEIGHT_QUANTIZATION = "int8"
$env:ISOCLINE_INFER_INT8_BACKEND = "adaptive"
```

The log line "INT8 backend requested: adaptive; adaptive modules: 168/168" confirms that supported native modules were selected; the legacy weight-loader message "INT8 reference (FP32 scales)" describes the original storage format and is unchanged. It does not prove each forward used a native kernel: large/unsupported shapes use reference. Keep model dtype unchanged after quantization; restart to switch backends. Native compilation errors fail loudly; not hidden by fallback.

Rollback without editing: set backend=reference or weight_quantization=fp16 and restart. To remove source patch entirely, restore the backup after stopping the server.

## Validation

Python syntax, patch-anchor matching and idempotence, and archive integrity are statically verified. No CUDA/PyTorch execution is available in the packaging environment. Target Windows CUDA compilation, full regression, actual model parity and serving benchmarks are still required.
