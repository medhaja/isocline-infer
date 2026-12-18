# Isocline Infer V2-M4B — quality recovery for K8/V4 KV

> Historical milestone notes. The current repository already includes these changes. Do not reapply the old patch-installation commands; original hash-bound installers are archived under `history/v2_pre_rebrand/patches/`.

Requires the applied M4A patch. M4A correctness passed (59 tests), but none of
the compressed candidates passed the Qwen smoke quality gate. K8/V4 G16 was
closest (15.95% max logit relative RMSE, 96.3% top-1, 100% top-5).
M4B retains eight-bit keys and experiments with independent K and V groups and
affine (unsigned 0..15, min/scale) values. Stored metadata is FP16 unless
otherwise noted; all quantization/dequantization arithmetic is FP32. The
quantizer uses the actual stored scales and handles constant/tiny groups.

| Mode | Key group / scale | Value group / scheme | Bytes/head/token K+V | KV pool MiB* |
|---|---|---|---:|---:|
| fp16 | - | - | 256 | 192 |
| int8_g32 (M3C) | 32 / FP32 | 32 / symmetric FP32 | 144 | 108 |
| k8g16_v4s8 | 16 / FP16 | 8 / symmetric FP16 | 120 | 90 |
| k8g16_v4s4 | 16 / FP16 | 4 / symmetric FP16 | 136 | 102 |
| k8g16_v4a16 | 16 / FP16 | 16 / affine FP16 | 120 | 90 |
| k8g16_v4a8 | 16 / FP16 | 8 / affine FP16 | 136 | 102 |
| k8g8_v4a16 | 8 / FP16 | 16 / affine FP16 | 128 | 96 |
| k8g32_v4a8 | 32 / FP32 | 8 / affine FP16 | 136 | 102 |

*24 layers, 2 KV heads, D=64, 1024 public blocks of 16 tokens. These are
calculated physical payload+metadata sizes, excluding graph scratch, weights,
temporary tensors and allocator overhead. Every new candidate saves 6–18 MiB
relative to M3C, not 50% of end-to-end VRAM.

## PowerShell

Run from the repository root after extracting the ZIP:

```powershell
python .\apply_mixed_kv_m4b.py --check
python .\apply_mixed_kv_m4b.py
python -m pytest tests/test_mixed_kv_reference_m4b.py tests/test_packed_kv_reference_m4a.py -v
python -u -m benchmarks.benchmark_mixed_kv_m4b
python -u -m benchmarks.benchmark_mixed_kv_quality_m4b
```

The installer only modifies the existing cache factory, checks its exact
M4A hash, retains a backup and is idempotent. All previous cache modes and
the FP16 default are unchanged. No new CUDA compilation is required.

The quality script runs the unchanged three-prompt teacher-forced workload
and an independent three-prompt suite for original passers, with an M3C
native INT8 control on both suites and the M4A K8/V4 control on the original
suite. FP16 weights in all arms, cache-only comparison. Same acceptance
gate, separately on both suites: max raw relative logit RMSE <= 12%, top1
>= 90%, top5 >= 95%. Select the lowest-memory eligible new format(s).
If no format passes the quality gate, this is a valid negative result, not
a runtime failure, and no M4B format is selected. Do not loosen gates.
These are smoke tests, not a broad evaluation of language-model quality.

The reference is intentionally not optimized for throughput. The synthetic
benchmark logs eager write/decode latency, attention drift and memory;
a quality-passing candidate is required before native kernels are warranted.
Return tests, benchmark, quality log and JSON summary.
