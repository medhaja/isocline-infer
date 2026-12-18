# Isocline Infer W4A16 packed INT4 reference

> Historical milestone notes. The current repository already includes these changes. Do not reapply the old patch-installation commands; original hash-bound installers are archived under `history/v2_pre_rebrand/patches/`.

Optional symmetric signed 4-bit weights, two nibbles per uint8, FP32 per-output-channel / per-K-group scales. Group sizes 32, 64 or 128; default 128. Right-padding supports arbitrary K. References dequantize weights before F.linear, so this is a storage and correctness milestone, not a native INT4 kernel or throughput improvement claim.

The same seven transformer projections per decoder layer are converted after loading and tying weights. Embeddings, LM head, norms and KV cache are untouched. FP16 and INT8 retain their existing paths; default FP16 unchanged. No changes to attention, MLP, decoder, server, dispatcher, or existing CUDA kernels.

## Install

Stop any running server, extract the ZIP into the project root, and use your working CUDA setup. The guarded patch checks both original files before writing. It updates only the existing loader and the old test's unsupported-mode sentinel (int4 -> int3). It preserves that test's rejection assertion. Both original files are backed up with the .before_int4 suffix. It refuses if anchors do not match; do not manually force the patch.

```powershell
python apply_int4_reference.py --check
python apply_int4_reference.py
$env:ISOCLINE_INFER_WEIGHT_QUANTIZATION = "fp16"
$env:ISOCLINE_INFER_INT8_BACKEND = "reference"
python -m pytest tests/test_int4_quantization.py tests/test_int4_weight_loader.py -v
python -m pytest tests -q
```

69 new tests expected (57 quantization/linear/graph, 12 real-loader synthetic checkpoint). Expected cumulative 923 if the previous full collection had 854 tests. Keep FP16 default for the normal regression; the INT4 loader tests explicitly opt in. Tests include exact packing, tail padding, per-group bounds, bias, rank/empty inputs, graph replay, state dict, invalid inputs and tied weights. No new CUDA compilation needed.

## Real checkpoint smoke test

```powershell
cmd.exe /d /c "python -u -m benchmarks.check_int4_model 2>&1" | Tee-Object -FilePath int4_reference_model.log
```

Loads FP16, reference INT8, INT4 group 64, INT4 group 128 sequentially; compares memory allocation and finite logits using eight short natural-language prompts. Reports teacher-forced NLL over those prompt tokens, logit cosine and MAE, final-token top1 agreement and top5 overlap. This small corpus is a smoke check, not a validated language quality evaluation. Use --groups 32 64 128 for all group sizes, and --model-path if needed.

## Memory estimate

For Qwen's 357,826,560 quantized projection weights (no K padding required at group 128):
- FP16 projection weights: 682.50 MiB.
- INT4 packed bytes: 170.625 MiB.
- FP32 group scales (128): 10.664 MiB.
- INT4 projection weight+scale storage: 181.289 MiB (~73.4% lower than FP16 projection weights).
This excludes embeddings, LM head, other buffers, bias, transient dequantization and CUDA graph pool. Actual total GPU allocation and peak memory must be measured.

## Configuration and rollback

Set ISOCLINE_INFER_WEIGHT_QUANTIZATION=int4 and ISOCLINE_INFER_INT4_GROUP_SIZE=128 or 64 only when explicitly testing INT4. Restore ISOCLINE_INFER_WEIGHT_QUANTIZATION=fp16 or int8 and restart to roll back. The existing adaptive backend setting affects INT8 only. Do not change model dtype after quantization; group scales must remain FP32. Do not overwrite original safetensors with quantized state dict. Reference INT4 is likely slower than FP16, particularly for larger batches, so do not deploy it as a speed optimization.

To remove source patch, stop server and restore isocline_infer/models/weight_loader.py.before_int4 and tests/test_int8_weight_loader.py.before_int4.

Python syntax, source patch anchors, idempotence, nibble layout arithmetic and archive integrity statically checked. PyTorch/CUDA execution not available in packaging environment; all runtime tests and model-quality checks need target validation before any fused INT4 CUDA kernel work.
