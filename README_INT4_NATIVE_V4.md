# Isocline Infer INT4 Native V4 — experimental adaptive dispatcher

> Historical milestone notes. The current repository already includes these changes. Do not reapply the old patch-installation commands; original hash-bound installers are archived under `history/v2_pre_rebrand/patches/`.

Target: RTX 3060 Laptop GPU (SM86), Windows, Python 3.12, PyTorch 2.15+cu132.
Prerequisites: existing INT4 reference/calibration and native V1/V2/V3 patches.
V4 adds six Python files and this README only (no existing server/model files overwritten). It is not
wired into the model, engine, or existing INT4 backend environment variables.

## 1. Validate V3 first

From your Isocline Infer repo root, stop the serving process, then:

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

Run the benchmark only after 329 V3 tests pass with no skips or failures.
If compilation, tests, or parity fails, stop and send the relevant log.
Use default rows/splits/ops/repeats. Keep AC power and stable GPU conditions.

## 2. V4 offline tests and dispatch profile

Extract this ZIP into the repo root, merging folders. Run:

```powershell
python -m unittest discover -s tests -p test_int4_dispatch_profile.py -v
python -m benchmarks.build_int4_dispatch_profile --tests int4_native_v3_tests.log --benchmark int4_native_v3_benchmark.log --output int4_dispatch_sm86_g64.json
```

Expected 7 offline unittest methods (with multiple subtests), and 28 shapes
in the resulting profile. The builder refuses to overwrite an existing profile;
choose a new filename for a fresh run. It accepts PowerShell UTF-16 or UTF-8
logs. It rejects missing parity marker, incomplete/default-sweep mismatches,
nonpositive timings, and nonpassing V3 test summaries. The profile is tied to
the measured GPU name, torch version, SM count, group size, exact K/N/M and
bias presence. It is intended for local experiments, not a portable preset.
Do not edit the generated profile to bypass validation.

Policy: fastest measured native backend unless a lower-workspace candidate is
within 5% of that time (priority V1, V2, then ascending explicitly requested
Split-K sizes). The heuristic V3 auto column is reported by V3 but deliberately
not selected here. FP16/reference are not dispatch candidates: the selected
backend must consume the existing packed INT4 representation. FP16 comparison
is printed for future precision policy. Unknown or unmeasured shape/group/bias
uses V1; no interpolation, no runtime tuning or dequantized weight caching.
V3 explicit split counts are clamped by the existing V3 kernel.

## 3. Validate adaptive GPU correctness and performance

```powershell
cmd.exe /d /c "python -m pytest tests/test_int4_adaptive.py -v 2>&1" | Tee-Object -FilePath int4_native_v4_tests.log
cmd.exe /d /c "python -u -m benchmarks.benchmark_int4_adaptive --profile int4_dispatch_sm86_g64.json 2>&1" | Tee-Object -FilePath int4_native_v4_benchmark.log
```

Expected 12 GPU cases (including V1/V2/V3 and unprofiled shape fallback,
CUDA Graph replay with changed activations, two calls in capture).
Benchmark uses same-input FP16 and direct vs adaptive graph replay; adaptive
must match the chosen kernel and the INT4 reference. This does not measure
Python eager dispatch overhead or serving throughput. Do not run V4 benchmarks
or integrate if the GPU tests fail. Send V3/V4 tests, V3/V4 benchmark logs,
and the JSON profile for review.

## 4. Future integration

After profiling and validation, instantiate Int4Adaptive once per target device
outside CUDA Graph capture with DispatchProfile.load(profile_path). Call it with
(x, packed_weight, scales, group_size, bias). It uses the same V1/V2/V3
packed format. Group-size or shape misses use V1. The object preloads selected
extensions serially; never initialize it during capture. It performs no runtime
benchmark or value-dependent synchronizations. Graph dispatch is based on actual
activation tensor shape, not the count of live tokens.

Next: wire opt-in model backend, compare mixed precision configurations, check
full regression, evaluate logits/generated tokens and memory/HTTP throughput,
then implement GPTQ-style second-order calibration. Performance gate for a
production default is end-to-end evidence, not this microbenchmark alone.

Validation in patch authoring environment: seven stdlib offline tests passed,
Python compilation and ZIP integrity checked. No torch, CUDA GPU, or Windows
compiler was available, so native loading, GPU correctness and timing are not
verified here.
