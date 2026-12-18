# Native INT4 split-K GEMM V3

> Historical milestone notes. The current repository already includes these changes. Do not reapply the old patch-installation commands; original hash-bound installers are archived under `history/v2_pre_rebrand/patches/`.

Standalone experimental W4A16. Requires installed INT4 reference/calibration,
V1 and V2. Adds new source, no server/model integration or file overwrites.
Uses the same signed packed nibble format and FP32 scales as V2, but partitions
whole K tiles among split planes. Each CTA computes FP32 partial outputs, and
a separate reduction sums in fixed split order and applies bias once. Split=1
uses no workspace. Explicit split counts 1..32 are clamped to the number of K
tiles. Split=0 is an occupancy heuristic (four CTAs per SM target), not an
autotuned optimum. Per-call partial workspace <=64 MiB; cumulative graph pools
can be larger. No atomics or startup autotuning. SM70+ source, intended target SM86.

Stop serving and run from Isocline Infer root:
```powershell
# Activate your existing Python/CUDA development environment first.
.\setup_cuda_env.ps1
$env:TORCH_CUDA_ARCH_LIST = "8.6"
$env:MAX_JOBS = "2"
$env:ISOCLINE_INFER_WEIGHT_QUANTIZATION = "fp16"
$env:ISOCLINE_INFER_INT8_BACKEND = "reference"
python -m isocline_infer.kernels.int4_gemm_splitk
cmd.exe /d /c "python -m pytest tests/test_int4_gemm_splitk.py -v 2>&1" | Tee-Object -FilePath int4_native_v3_tests.log
cmd.exe /d /c "python -u -m benchmarks.benchmark_int4_gemm_splitk --group-size 64 2>&1" | Tee-Object -FilePath int4_native_v3_benchmark.log
```
329 expected tests: 211 inherited V2 cases on automatic splits, 90 explicit split
cases, 24 repeated replay cases, 4 additional guards/bias/alignment cases.
Benchmark measures FP16, INT4 reference, V1, V2, V3 auto and requested splits
1,2,4,8,16,32. Timings are CUDA event medians under graph replay on identical inputs;
explicit split counts can map to the same effective count after clamping.
No inference throughput or model quality guarantee. Use results to choose dispatch.
Python syntax, ZIP integrity and CUDA source inspection performed locally;
CUDA compilation and actual GPU parity/performance must be verified on laptop.
