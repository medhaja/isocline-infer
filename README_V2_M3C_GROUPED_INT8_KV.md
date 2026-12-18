# Isocline Infer V2-M3C: grouped INT8 KV corrective experiment

> Historical milestone notes. The current repository already includes these changes. Do not reapply the old patch-installation commands; original hash-bound installers are archived under `history/v2_pre_rebrand/patches/`.

M3B compiled; 61 tests + 6 subtests passed, all 20 kernel benchmark shapes
passed. Real Qwen smoke gate failed (14.16% worst raw relative logit RMSE vs
12% gate despite 27/27 top-1 and top-5 inclusion). Fixed32 serving median
209.77 TPS FP16-cache vs 156.60 TPS INT8-cache (25.35% regression).
Do not enable M3B by default or weaken the quality gate.

M3C adds opt-in int8_g32 and int8_g16 formats. Independently scale each
32- or 16-element group of the 64-element head with FP32 scales. At the
same Qwen2.5-0.5B 1024-block capacity (excluding scratch), expected pool
sizes are 108 and 120 MiB, versus FP16 192 MiB and G64 INT8 102 MiB.
Extra scales trade some compression for lower local quantization error;
real model quality improvement is not assumed.

Native grouped scatter, direct split-KV decode, fused gather/dequant
returning the original [1,H,T,D] layout. Two explicit decode backends:
native and dense (native gather + existing FP16 vectorized attention).
Dense route uses the existing engine's metadata invariant: at least one
valid slot per row, including scratch padded rows. Native route supports
all-masked rows. No default or automatic speed-based dispatch is changed.
Inherited allocator ownership, graph scratch and prefix COW copy all
scale arrays and packed values. All source modifications are additive
except one guarded factory branch in the M3B file.

## Validation
Use your existing Isocline Infer repository with M3A and M3B applied.
    .\setup_cuda_env.ps1
    $env:TORCH_CUDA_ARCH_LIST = "8.6"
    $env:MAX_JOBS = "2"
    Remove-Item Env:ISOCLINE_INFER_KV_CACHE_DTYPE -ErrorAction SilentlyContinue
    Remove-Item Env:ISOCLINE_INFER_INT8_KV_DECODE -ErrorAction SilentlyContinue
    Remove-Item Env:ISOCLINE_INFER_INT4_TILED_PROFILE -ErrorAction SilentlyContinue
    python apply_int8_kv_m3c.py
    python -m isocline_infer.kernels.int8_kv_group
    python -m pytest tests/test_int8_kv_group_m3c.py -v
    python -u -m benchmarks.benchmark_int8_kv_group_m3c
    python -u -m benchmarks.benchmark_int8_kv_group_quality_m3c
    python -u -m benchmarks.benchmark_int8_kv_group_serving_m3c --mode int4 --repeats 2

Expected 22 new GPU test cases (8 write/gather, 8 decode, 4 graph, 2 COW).
Microbenchmark compares all four grouped options and original G64 native to
actual engine FP16 vectorized decode; not the standalone FP32 reference.
Quality test repeats the same 3 prompts and teacher-forced FP16-weight
decode trajectory for all four candidates; retains the original 12%
raw relative logit RMSE gate, additionally requires >=90% top-1 and >=95%
top-5 inclusion. It reports centered RMSE and KL separately (no gate relaxation).
Prefer G32 if it has qualifying candidates, else G16. Serving benchmark
runs only selected group quality-passing routes and FP16 cache control.
It uses V10 fresh-server fixed32 accounting, not M2 overlay; if no
candidate passes, it stops before serving. No claims of measured quality
or latency improvements until your logs arrive. Quality remains a smoke
test, not comprehensive language evaluation.

Opt-in after validation:
    $env:ISOCLINE_INFER_KV_CACHE_DTYPE = "int8_g32"
    $env:ISOCLINE_INFER_INT8_KV_DECODE = "dense"
Choose the tested winning format/backend only. Unset both flags to restore
FP16. Previous M3B int8 mode remains available for comparison.

Authoring validation: syntax compilation and guarded installer dry run,
install and reapply against the exact M3B source succeeded. CUDA, PyTorch
and GPU unavailable on authoring host; compile and validate locally.
