# Native INT4 GEMM V2

> Historical milestone notes. The current repository already includes these changes. Do not reapply the old patch-installation commands; original hash-bound installers are archived under `history/v2_pre_rebrand/patches/`.
Additive standalone experimental W4A16 Tensor Core implementation. Requires
INT4 reference/calibration, INT4 GEMV V1 and INT8 GEMV V1 benchmark helper.
No existing files or server defaults modified. Uses 16x64x64 tiles, four
WMMA warps, FP16 shared A/B tiles and FP32 accumulators; signed INT4 codes
are dequantized per group directly into shared B. Supports group sizes
32/64/128, padded K tails, partial M/N tiles, bias, ranks and graph capture.
FP16 dequantization rounding matches reference; numerical summation order
may differ. Supports SM70+ in source, target validated by user on SM86.

Stop the serving process before running, from repository root:
```powershell
# Activate your existing Python/CUDA development environment first.
.\setup_cuda_env.ps1
$env:TORCH_CUDA_ARCH_LIST = "8.6"
$env:MAX_JOBS = "2"
$env:ISOCLINE_INFER_WEIGHT_QUANTIZATION = "fp16"
$env:ISOCLINE_INFER_INT8_BACKEND = "reference"
python -m isocline_infer.kernels.int4_gemm
cmd.exe /d /c "python -m pytest tests/test_int4_gemm.py -v 2>&1" | Tee-Object -FilePath int4_native_v2_tests.log
cmd.exe /d /c "python -u -m benchmarks.benchmark_int4_gemm 2>&1" | Tee-Object -FilePath int4_native_v2_benchmark.log
```

211 tests expected: 180 parity, 18 graph, 7 special cases, 6 aligned partial
tile cases. Benchmark compares identical activations and packed tensors under
graph replay with rotated order. It includes original FP16, cached
dequantized FP16, reference INT4, GEMV V1, GEMM V2. No speedup guaranteed:
WMMA may underutilize GPU for small M/N and large K; consider split-K only
after reviewing benchmark. No inference service, accuracy or regression
claim until tested. Author verified Python syntax/ZIP contents and examined
CUDA source; PyTorch/CUDA runtime unavailable in author environment.
