# NanoServe W8A16 WMMA V2 — standalone experiment

Requires existing INT8 reference and GEMV V1 patches. All six files are new. No model integration. Requires CUDA SM70+ (target SM86).

CTA computes 16 x 64 outputs, K tile 64, four warps each computing a 16 x 16 fragment. FP16 inputs, INT8 weights, FP32 per-output scales. Dequantization rounds to FP16 in shared memory, FP32 WMMA accumulation, bias and FP16 cast in epilogue. Shared stride 72, aligned WMMA pointers, zero padding for tails. Aligned vector loads and scalar fallback. No global dequantized matrix.

Run in configured MSVC NanoServe environment:

```powershell
python -m nanoserve.kernels.int8_gemm
python -m pytest tests/test_int8_gemm.py -v
python -m benchmarks.benchmark_int8_gemm
```

96 tests (84 parity, 8 graph, 4 edge). Compare four backends on identical data. CUDA Graph timings exclude startup, quantization, serving. V2 is a correctness-first tiled WMMA baseline, not guaranteed faster than cuBLAS. It is not an INT8 Tensor Core multiply: weights dequantized to FP16 before FP16 MMA. Python syntax validated; compilation and CUDA execution require target machine.
