# Isocline Infer W8A16 Split-K GEMM V3

> Historical milestone notes. The current repository already includes these changes. Do not reapply the old patch-installation commands; original hash-bound installers are archived under `history/v2_pre_rebrand/patches/`.

Experimental standalone CUDA kernel. Requires the existing INT8 reference, native GEMV V1 and WMMA GEMM V2 patches. All six files have new names; existing model code, files, and dispatch remain unchanged.

## Design

- Keep the V2 16 x 64 output tile, four warps per CTA, K tile of 64, FP16 WMMA and FP32 accumulators.
- Divide whole K tiles into disjoint, balanced groups; launch one CTA for each output tile and K partition.
- Dequantize INT8 weights to FP16 in shared memory using FP32 per-output scales. This is **weight-only INT8**, not INT8 Tensor Core arithmetic.
- Each split writes a disjoint FP32 partial-output plane. A second kernel reduces the planes in fixed order, adds bias once, and writes FP16.
- Split count 1 bypasses the workspace and extra reduction; requested counts 1..32 clamp to the number of K tiles.
- Auto selection (split_k=0) tries powers of two until enough CTAs for about four per SM, with caps at 32, K tiles, and a 64 MiB FP32 workspace per call. It is a provisional heuristic, not a measured dispatch policy.
- Temporary workspace can increase graph memory. Use fewer splits if memory pressure is observed.
- CUDA extension is intended for SM70+, to be tested on the user's SM86 after installation. Build before capturing a CUDA Graph.

## Install/run

Extract the archive into the repository root. In the working Isocline Infer PowerShell, use the environment script that restored the regression:

```powershell
. .\setup_env.ps1
python -m isocline_infer.kernels.int8_gemm_splitk
cmd.exe /d /c "python -m pytest tests/test_int8_gemm_splitk.py -v 2>&1" | Tee-Object -FilePath int8_native_v3_tests.log
cmd.exe /d /c "python -u -m benchmarks.benchmark_int8_gemm_splitk 2>&1" | Tee-Object -FilePath int8_native_v3_benchmark.log
```

For a quick performance check, use `python -m benchmarks.benchmark_int8_gemm_splitk --rows 1 16 32 --replays 30 --repeats 3`. Run the full benchmark for final comparison.

Tests: 138 cases, including 96 original-style parity/graph/edge cases, 30 explicit split cases, 8 multi-call down-projection replay cases, and 4 additional split edge cases. Expected full regression count: 764 if all existing 626 and new 138 tests pass.

Benchmark: same four Qwen projection shapes and seven row counts as V2, reporting CUDA Graph event medians, original FP16, INT8 reference, V1, V2, V3 auto and V3 explicit splits. All INT8 candidates are checked against the INT8 dequantized FP16 reference; original FP16 is only timed, not expected to match quantized weights exactly. Best split is selected offline from measured timings, not a production dispatcher. Repeated split counts may be equivalent after clamping. Compare V3 latency vs V2 especially on K=4864,N=896; include reduction overhead. No predicted speedup or end-to-end HTTP performance claims.

The Python files and packaging have been statically checked. CUDA compilation, correctness, numerical tolerances, performance, and memory use still require validation on the target Windows GPU. No model integration is enabled by this patch.
