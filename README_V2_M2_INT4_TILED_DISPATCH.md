# Isocline Infer V2-M2: opt-in measured Tensor Core dispatch

> Historical milestone notes. The current repository already includes these changes. Do not reapply the old patch-installation commands; original hash-bound installers are archived under `history/v2_pre_rebrand/patches/`.

Requires the V1 release (V4 dispatch profile, V5 native INT4 model hook, V10 serving
benchmark) and the successfully compiled V2-M1 tiled extension. This ZIP does not
overwrite V1 native CUDA code or model checkpoints. The installer adds one guarded
startup branch to the V5 module, creates an original-source backup, and is idempotent.

The included profile is generated from the RTX 3060 Laptop GPU's V2-M1 logs: all
310 tests passed, 32/32 benchmark shapes passed. Thirteen measured shapes beat the
fastest existing native path by at least 1.10x. The overlay selects only those exact
(K,N,M,bias,group size) matches. The remaining shapes and alignment mismatches retain
the existing route; group=64, SM86, model GPU/PyTorch/SM count and canonical V4
profile identity must match. The M1 log did not include a base hash; the builder
cross-checks each observed adaptive route against the supplied V4 profile before
binding its canonical hash. The speedups are kernel-only, not serving claims.

## Installation and validation (PowerShell, repo root, isocline_infer environment)

    Expand-Archive -Path "$HOME\Downloads\isocline_infer_v2_m2_int4_tiled_dispatch_patch.zip" -DestinationPath . -Force
    .\setup_cuda_env.ps1
    $env:TORCH_CUDA_ARCH_LIST = "8.6"
    $env:MAX_JOBS = "2"
    Remove-Item Env:ISOCLINE_INFER_INT4_TILED_PROFILE -ErrorAction SilentlyContinue
    python apply_int4_tiled_m2.py
    python -m pytest tests/test_int4_tiled_profile_m2.py tests/test_int4_tiled_dispatch_m2.py tests/test_int4_native_model.py -v
    python -u -m benchmarks.benchmark_int4_tiled_dispatch
    python -u -m benchmarks.benchmark_int4_tiled_serving --mode int4 --repeats 2

Expected new tests: 25 (6 CPU and 19 GPU); V5 tests are extra. The fresh-server
HTTP benchmark alternates baseline/tiled then tiled/baseline, runs the V10 fixed32
workload, checks 128 requests and accounting per run, verifies the startup marker,
and reports median serving TPS only as an equal-budget speedup if all runs reach
their full token budget. It checks overlay activation, not per-server kernel usage
counts; the standalone integrated microbenchmark verifies all selected routes.
Keep the server port free before running. The output folder and ZIP must not already
exist; use --output-dir with a new name for subsequent runs. For identical packed
checkpoint A/B add --mode activation_weighted and a distinct --output-dir.

## Opt-in application

After GPU parity and serving validation, to enable the overlay for normal adaptive
INT4 starts (existing INT4 configuration and base profile still required):

    $env:ISOCLINE_INFER_INT4_TILED_PROFILE = (Resolve-Path .\int4_tiled_sm86_g64_m2.json).Path

Unset ISOCLINE_INFER_INT4_TILED_PROFILE to restore V1 behavior. The A/B runner
automatically changes this variable in child server launches and restores any
previous value. Existing FP16, INT8 and reference INT4 paths are unchanged.

If a different V4 profile is installed, regenerate using the actual successful M1
logs and local profile (profile builder refuses incompatible observed legacy routes):

    python -m benchmarks.build_int4_tiled_profile --benchmark v2_m1_benchmark.log --tests v2_m1_tests.log

No CUDA tests were executed on the patch authoring host. Run the GPU tests and
benchmarks before making the overlay a default. No inference quality or end-to-end
improvement is claimed yet.
