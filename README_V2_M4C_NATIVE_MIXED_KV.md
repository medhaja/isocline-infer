# Isocline Infer V2-M4C — native K8-G8 / affine V4-G16 paged KV

> Historical milestone notes. The current repository already includes these changes. Do not reapply the old patch-installation commands; original hash-bound installers are archived under `history/v2_pre_rebrand/patches/`.

Requires V2-M4B. M4B selected k8g8_v4a16 after two 27-sample quality suites
(max relative logit RMSE 8.41% and 5.58%; top1/top5 100% in both).
Specialized SM86-friendly CUDA extension:
- Per-warp quantize/scatter, K signed INT8 G8 and V unsigned affine INT4 G16.
- FP16 scales/minima, use actual stored scales and preserve M4B finite-FP16
  endpoint reconstruction semantics.
- Fused gather/dequant, plus split-KV FP32 online-softmax decode, including
  masked/empty partitions. Existing dense engine as alternate backend.
- Existing block allocator, scratch reservation, prefix COW and layout reused.
  128 bytes per head/token = 96 MiB pool for Qwen2.5 0.5B with 1024x16 public
  tokens, vs 108 MiB INT8 G32 and 192 MiB FP16. Not end-to-end VRAM.

Backend setting for ISOCLINE_INFER_KV_CACHE_DTYPE=k8g8_v4a16:
ISOCLINE_INFER_MIXED_KV_DECODE=reference (default, M4B unchanged), native, or dense.
Other formats and default FP16 unchanged. No automatic promotion based on
standalone kernel speed.

## Validation

From existing repository root after extraction and Windows CUDA env setup:
```powershell
python .\apply_mixed_kv_m4c.py --check
python .\apply_mixed_kv_m4c.py
python -u -m isocline_infer.kernels.mixed_kv_native
python -m pytest tests/test_mixed_kv_native_m4c.py tests/test_mixed_kv_reference_m4b.py tests/test_packed_kv_reference_m4a.py tests/test_int8_kv_group_m3c.py -v
python -u -m benchmarks.benchmark_mixed_kv_native_m4c
python -u -m benchmarks.benchmark_mixed_kv_quality_m4c
python -u -m benchmarks.benchmark_mixed_kv_serving_m4c
```

The installer checks the M4B factory hash, saves a backup, and is idempotent.
Tests compare stored scale/offset and unpacked payload with M4B, gather versus
the same physical cache's reference representation, split-KV vs FP32 reference
including all-masked rows, graph replay with changing inputs, and prefix COW.
The dense route retains the engine's at-least-one-valid-slot-per-row contract.
Synthetic attention error vs FP16 is reported but not confused with native
arithmetic parity vs the same compressed cache.

Quality is repeated on the same M4B original/holdout prompts (FP16 weights),
with INT8 G32 and M4B reference controls. Native and dense routes must each pass
both unchanged gates: max raw relative logit RMSE <=12%, top1 >=90%, top5 >=95%.
The serving benchmark runs only passing accelerated routes alongside FP16 and
INT8 G32 controls using the existing fixed32 INT4 weight workload, two repeats
with alternating order and identical token budget checks. It records aggregate
TPS, latency, graph coverage, memory and raw logs. Serving is skipped if neither
route qualifies. Use a new --output-dir if rerunning. Stop and upload logs on
any error; do not force an unexpected source hash.

No performance claim until measured on target GPU. CUDA toolchain unavailable
in the patch-generation environment, so actual compilation and runtime are
pending Windows GPU validation.
