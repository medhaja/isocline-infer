# Isocline Infer V2-M3A: INT8 paged KV reference data plane

> Historical milestone notes. The current repository already includes these changes. Do not reapply the old patch-installation commands; original hash-bound installers are archived under `history/v2_pre_rebrand/patches/`.

This patch is additive. It does not change the serving model, PagedKVCache,
prefix cache, scheduler, native attention, allocator or M2 default. M2 serving
comparison was 203.77 TPS for V1 vs 185.07 TPS for tiled, so keep M2 disabled.
M2 serving completed, but M2 GPU correctness/microbenchmark logs were not provided.

## Design
- Symmetric signed int8 [-127,127], independent K and V scales for each
  physical token and KV head, stored in FP32. Zero vector scale is 1.
- Layout [layer, block, block offset, KV head, head dim] and same layout
  without final dimension for scales.
- Quantized physical scatter, gather/dequantization, block copy of data + scales
  (COW data plane, not ownership), and constructor-reserved scratch slots.
- Fixed-shape padded GQA reference decode with zero output for empty padded rows.
  No host scalar extraction during capture. Caller owns valid unique writes,
  initialized active slots, complete block tables and valid context lengths.
- Qwen2.5-0.5B: 24 layers, 2 KV heads, D=64, 1024 blocks x 16:
  192 MiB FP16 vs 102 MiB INT8 plus FP32 scales, 46.875% persistent payload saving
  (excluding scratch/temporary buffers). Equal payload budget allows about 1.88x
  tokens, not a claim about total engine memory or maximum context.
- Dense dequantization is deliberately a reference. It may be slower and can
  need more temporary memory than FP16; native fused decode is the next step.
  Random-tensor quality is not actual model quality.

## Run
Activate the Isocline Infer Conda environment and use the repo root:
    .\setup_cuda_env.ps1
    python -m pytest tests/test_int8_kv_layout_m3.py tests/test_int8_kv_reference_m3.py -v
    python -u -m benchmarks.benchmark_int8_kv_reference

Expect 24 test cases on CPU + CUDA (3 layout, 21 PyTorch), with no CUDA skips
on the target laptop. The benchmark reports actual tensor byte counts,
allocator deltas, quantized write and dense reference decode times, all 9
decode shapes and 5 write shapes, synthetic RMSE and max absolute errors.
It runs isolated from the server and uses the previous V3 graph timing helper.

Only the three stdlib layout tests and Python syntax compilation ran in the
authoring environment (no PyTorch/CUDA). Validate the full test matrix locally.
For M3B, provide current source snapshot (only .py/.cpp/.cu/.cuh/.h/.hpp
under isocline_infer/) before modifying existing cache or real attention paths.
