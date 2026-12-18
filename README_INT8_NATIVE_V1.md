# Isocline Infer native W8A16 GEMV V1

> Historical milestone notes. The current repository already includes these changes. Do not reapply the old patch-installation commands; original hash-bound installers are archived under `history/v2_pre_rebrand/patches/`.

Standalone experiment. No existing files replaced. Quantization reference patch is required.

- One warp per activation row and output channel; four warps per CTA.
- Vectorized char4/half2 reads for aligned K divisible by four; scalar fallback otherwise.
- FP32 scale, dequantize to FP16 in registers (matches reference rounding), FP32 accumulation, optional FP16 bias, FP16 output.
- No full dequantized weight buffer; no Tensor Core tiling or cross-row weight reuse yet.
- Same current CUDA stream; preload before CUDA Graph capture. Inference only; no backward.
- Windows JIT loader temporarily supplies explicit compiler discovery path, restores PyTorch module attribute afterwards. Set MSVC/SDK env as before; do not compile concurrently in multiple threads of same process.

From repo root, stop server and activate isocline_infer. Use the existing MSVC/SDK environment. Set TORCH_CUDA_ARCH_LIST=8.6 and MAX_JOBS=2 on the RTX 3060.

```
python -m isocline_infer.kernels.int8_gemv
python -m pytest tests/test_int8_gemv.py -v
python -u -m benchmarks.benchmark_int8_gemv
```

50 CUDA test cases, including 40 parity, six graph replay, rank/empty, unaligned, zero and invalid inputs. Compare against the dequantized INT8 reference, not original FP16 weights. Benchmarks compare three backends, four Qwen projection shapes, seven row counts. CUDA graph event durations include GPU-side execution and graph scheduling, not server latency. No speedup is assumed. The large-batch kernel may lose to FP16 Tensor Core GEMM; decide dispatch based on measured shape results. Do not integrate before validation. CUDA code is uncompiled in the authoring environment; GPU validation required.
