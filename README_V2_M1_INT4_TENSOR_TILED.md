# Isocline Infer V2-M1: multi-fragment INT4 Tensor Core GEMM experiment

> Historical milestone notes. The current repository already includes these changes. Do not reapply the old patch-installation commands; original hash-bound installers are archived under `history/v2_pre_rebrand/patches/`.

Isocline Infer V1 already uses WMMA Tensor Cores in its INT4 GEMM and Split-K
kernels. This milestone explores improved tile/fragment reuse and packed
weight loads, not first-time Tensor Core support.

The new standalone extension adds four output tile candidates:
- 16x64: the familiar geometry with 128-bit activation loads and 32-bit
  packed weight loads (eight nibbles per load / one scale).
- 32x32: 2x2 warp arrangement; 32 activation rows share the decoded B tile.
- 32x64: two row fragments per warp; reuse B fragments across two M tiles.
- 16x128: two column fragments per warp; reuse A fragments across two N tiles.

Each computes FP16 activations times tile-local FP16 dequantized INT4
weights, with FP32 WMMA accumulators and one final FP16 rounding/bias.
This is **weight-only W4A16**, not integer INT4 Tensor Core arithmetic.
The same existing uint8 packed codes (low even/high odd), per-row/group
FP32 scales and group sizes 32/64/128 are accepted. No full-weight
dequantization, new checkpoint format, persistent extra weights or
Split-K global workspace. Bias and odd/tail dimensions are handled.
Unaligned buffers or K not divisible by eight use scalar staging.

This is an opt-in microbenchmark experiment. No changes to V1 loader,
dispatch profile, serving engine, scheduler, quantizers or existing kernels.
More register reuse can reduce CTA count/occupancy or increase register
pressure; a larger tile is not necessarily faster, particularly at low M.
Measured winners must be validated before model integration.

## Build, tests, benchmark on your existing Windows/Isocline Infer environment

From Isocline Infer root (existing MSVC/CUDA env initialized):
    python -m unittest discover -s tests -p test_int4_tensor_tile_layout.py -v
    python -m isocline_infer.kernels.int4_tensor_tiled
    python -m pytest tests/test_int4_tensor_tiled.py -v
    python -u -m benchmarks.benchmark_int4_tensor_tiled

5 stdlib layout/math tests and 310 GPU parameterized tests expected.
The GPU suite tests all tiles, group sizes, real Qwen projection shapes,
partial M/N/K, vector tails, unaligned activations and packed weights,
signed nibble order/group boundaries, padding, zero weight/bias, rank and
empty batches, GPTQ-style packed format, inference-only input validation
and repeated CUDA Graph replay.

32 benchmark shapes: 4 Qwen projection dimensions × M=1,4,8,16,32,64,128,256,
group size 64; measure FP16, INT4 reference, old GEMV (M<=64), GEMM,
Split-K auto, V1 adaptive policy and each new tiled kernel on identical
packed inputs. Graph-event timing is median of five repeats, 8 operations
per capture, 60 replays per repeat; unit is microseconds per operation.
All native outputs must match reference before measuring. Logs include
per-shape timing, winning tile, previous winner, relative RMSE/max absolute
error and percentage of shapes with at least 1.05x speedup against the
best measured previous candidate. No HTTP throughput claim follows from
this standalone benchmark. GEMV is deliberately omitted at M>64.

Authoring checks: Python syntax, five independent layout/geometry/alignment
tests, archive integrity. No installed PyTorch/NVCC/GPU on authoring host;
actual compilation, CUDA correctness and speed remain to be validated on
your RTX 3060 Laptop GPU. If compilation fails, retain complete build log.
