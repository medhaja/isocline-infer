# Isocline Infer V2-M3B: native INT8 KV cache

> Historical milestone notes. The current repository already includes these changes. Do not reapply the old patch-installation commands; original hash-bound installers are archived under `history/v2_pre_rebrand/patches/`.

M3A passed 24 tests and 6 subtests. Measured 192.375 MiB versus
102.199 MiB including 32 scratch slots (46.875% saving). The dense
reference was slower than FP16; this patch adds a fused data plane.

## New code
- Native CUDA quantize+scatter for strided FP16 [1,H,T,64], one warp per
  token/head, independent FP32 K and V scales. Read-only slot ownership is
  supplied by existing engine; callers must ensure finite FP16 K/V and unique
  valid writes.
- Native paged decode over existing flat slot IDs and bool masks. Warp online
  softmax and FP32 partition statistics, no dense dequantized K/V materialization.
  Context <=64 uses one kernel; larger contexts merge 64-token partitions.
  Q is strided FP16, head dimension 64; GQA supported; all-masked rows yield zero.
- Opt-in cache via ISOCLINE_INFER_KV_CACHE_DTYPE=int8. Existing FP16 path is default.
  All existing allocation/refcount/state logic remains inherited. Prefill and
  mixed/unsupported vectorized shapes continue to use gather/dequantize reference.
  Prefix COW copies both scale buffers with the valid K/V prefix, no requantization.
  Graph scratch storage is separate from allocator and included in actual payload.
  This is not yet an INT8 KV speed or quality claim.

## Install
Requires the previous M3A patch and the exact supplied current source snapshot.
The installer checks normalized SHA256 and exact source anchors on all three
files before edits, writes backups, and is idempotent. Source files changed:
isocline_infer/engine/paged_executor.py, isocline_infer/memory/prefix_cache.py,
isocline_infer/models/native_decode.py. It refuses changed versions. No previous
CUDA kernels or model assets overwritten.

Run in the Isocline Infer repo:
    .\setup_cuda_env.ps1
    $env:TORCH_CUDA_ARCH_LIST = "8.6"
    $env:MAX_JOBS = "2"
    Remove-Item Env:ISOCLINE_INFER_KV_CACHE_DTYPE -ErrorAction SilentlyContinue
    Remove-Item Env:ISOCLINE_INFER_INT4_TILED_PROFILE -ErrorAction SilentlyContinue
    python apply_int8_kv_m3b.py
    python -m isocline_infer.kernels.int8_kv_native
    python -m pytest tests/test_int8_kv_layout_m3.py tests/test_int8_kv_reference_m3.py tests/test_int8_kv_native_m3b.py tests/test_int8_kv_integration_m3b.py -v
    python -u -m benchmarks.benchmark_int8_kv_native_m3b
    python -u -m benchmarks.benchmark_int8_kv_model_quality_m3b
    python -u -m benchmarks.benchmark_int8_kv_serving_m3b --mode int4 --repeats 2

Expected 61 test cases (24 M3A + 33 native + 4 model/cache integration).
The kernel benchmark reuses the M3A data plane and V3 CUDA Graph timing helper;
it compares INT8 native vs INT8/FP16 dense reference, optionally existing native
FP16 via --fp16-native. Real model smoke test uses one FP16-weight model and
two caches, 3 prompts, teacher-forced identical decode tokens, reports RMSE,
KL and top-token agreement; this small smoke test is not perplexity or benchmark
quality evaluation.

The V10 fresh-server runner alternates FP16-cache and INT8-cache arms using
identical INT4 weights, M2 tiled overlay disabled, fixed32 workload. The FP16
baseline uses the existing default (PyTorch paged decode), whereas INT8 uses
native decode; speedup combines both differences. Optional --include-fp16-native
adds the native FP16 comparison. It validates pool size, startup route, request
accounting and idle invariants; startup marker does not count kernel calls.
Use another --output-dir if rerunning. For manual opt-in:
    $env:ISOCLINE_INFER_KV_CACHE_DTYPE = "int8"
Unset it to restore the default FP16 cache. No capacity increase is automatically
made; 1024 blocks are retained for fair comparison.

Authoring validation: Python syntax compiled; installer verified, applied and
reapplied against the supplied exact source. PyTorch and nvcc are unavailable
on the authoring host, so CUDA compile/testing, actual model validation and
serving benchmark must run on the target laptop before enabling by default.
