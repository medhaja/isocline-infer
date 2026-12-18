# Isocline Infer native INT4 GEMV V1

> Historical milestone notes. The current repository already includes these changes. Do not reapply the old patch-installation commands; original hash-bound installers are archived under `history/v2_pre_rebrand/patches/`.

Standalone experimental W4A16, no model/server routing changes.
Requires prior INT4 reference, calibration reference, and INT8 GEMV V1
patch (benchmark reuses benchmark_int8_gemv.measure). This kernel uses the same
packed uint8 low-even/high-odd signed nibble layout and FP32 group scales,
with FP16 dequantization rounding, FP32 accumulation, optional FP16 bias.
One warp computes one output for one activation row; four warps per CTA.
Even/aligned input uses half2 loads, otherwise scalar loads and odd-tail guard.
No persistent dequantized weights or tensor-core GEMM. Larger batches may be
slower than FP16/cuBLAS. No inference throughput or model quality claim.

Windows PowerShell (stop inference server first):
```powershell
# Activate your existing Python/CUDA development environment first.
.\setup_cuda_env.ps1
$env:TORCH_CUDA_ARCH_LIST = "8.6"
$env:MAX_JOBS = "2"
$env:ISOCLINE_INFER_WEIGHT_QUANTIZATION = "fp16"
$env:ISOCLINE_INFER_INT8_BACKEND = "reference"
python -m isocline_infer.kernels.int4_gemv
cmd.exe /d /c "python -m pytest tests/test_int4_gemv.py -v 2>&1" | Tee-Object -FilePath int4_native_v1_tests.log
cmd.exe /d /c "python -u -m benchmarks.benchmark_int4_gemv 2>&1" | Tee-Object -FilePath int4_native_v1_benchmark.log
```

145 tests: parity with exactly the same codes/scales, CUDA graph replay,
odd tails, unaligned input, explicit nibble/group boundary, empty and
higher-rank shapes, bias, invalid metadata, inference-only guard and
calibrated format. Reference parity does not imply parity with original
FP16 checkpoint or improved task quality. Benchmark uses identical inputs
and CUDA events under graph replay, rotating backend timing order.
The cached-dequant FP16 comparison is an idealized speed baseline with
uncompressed FP16 weights, not a memory-saving execution path.

Local validation: syntax, archive contents, manual CUDA source review;
no CUDA toolchain or PyTorch execution available in author environment.
No existing project files are overwritten.
