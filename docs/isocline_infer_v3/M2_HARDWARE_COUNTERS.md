# V3-M2: isolated projection hardware counters

## Preflight (owner, December 19, 2026)

CUDA FP16 synthetic LM-head probe passed on RTX 3060 Laptop GPU, SM 8.6,
PyTorch 2.15.0+cu132. Nsight Compute 2026.1.0 captured
`gemv2T_kernel_val` with nine replay passes and generated a report/CSV.
Nsight Systems 2025.6.3 generated a CUDA/NVTX timeline report and kernel
summary. This confirms tool and GPU-counter accessibility for the probe;
actual per-counter values were not supplied or analyzed yet. No additional
toolchain installation is needed for the planned capture.

## Workloads

Synthetic normalized weights and deterministic FP16 activations, verified
against the local Qwen2.5-0.5B config (24 layers, hidden size 896,
intermediate size 4864, two KV heads of width 64, vocabulary 151936).
No model checkpoint load; these do not reproduce natural hidden states.

| Projection | K | N | Bias |
|---|---:|---:|---|
| Q | 896 | 896 | Yes |
| K/V | 896 | 128 | Yes |
| O | 896 | 896 | No |
| Gate/up | 896 | 4864 | No |
| Down | 4864 | 896 | No |
| Dense LM head | 896 | 151936 | No |

Projection rows 1, 4, 64 are tested with both FP16 and base native adaptive
G64 (30 cases); LM head stays dense for 1 and 4 rows (2 cases). Gate and up
are represented individually, not a fused operator. Same input, bias, and
original FP16 weight seed across precision paths in each case. Native
dispatch choices use `ModelInt4Dispatch` and the existing SM86 G64 profile;
no tiled overlay, GPTQ, or policy changes. Q and O differ in bias and can
take different dispatch routes. Native parity is against the corresponding
dequantized reference, not against original FP16 weights; relative RMSE vs
FP16 is descriptive only. FP16 is checked against FP32 with TF32 disabled.
Graph output is checked against the same appropriate reference.

## Timing vs counters

- Uninstrumented timing always completes first. Eager CUDA event spans
  include submission gaps; graph measurements exclude capture and include
  replay overhead amortized across eight logical operations by default.
  Three independent spans per mode, 20 eager operations or graph replays
  per span. These are isolated operation times, not HTTP or model TPS.
- A separate process per selected capture prepares identical data,
  checks correctness and warms the chosen operator outside NVTX. Exactly
  one logical operation executes inside the range. There is no launch-count
  filter: all kernels in that range are collected (including any Split-K
  reduction, bias, or other helper). NCU replays kernels for counter
  collection; its durations are not substitutes for uninstrumented timings.
- SpeedOfLight, Occupancy, MemoryWorkloadAnalysis, LaunchStats and
  ComputeWorkloadAnalysis sections request throughput, launch, memory
  and pipeline information. Metrics may be unavailable on a GPU/version;
  retain missing values rather than claiming coverage. Default cache
  flushing can differ from serving; clocks are unmodified on WDDM.
  Timing runs use fixed FP16-then-adaptive ordering, so thermal/clock
  effects are not completely controlled. Compare repeated measurements
  before relying on small differences.
- Weight bytes are stored FP16 weight or packed bytes plus FP32 scales,
  not measured DRAM traffic or peak memory; bias storage omitted.
- The initial 12 captures include dense LM head, small Q/KV/O,
  gate/up and down with selected decode/prefill rows, and FP16 gate
  controls. The timing matrix is broader than the capture set.
  This is not a whole-model Nsight Systems trace. The profiler artifacts
  will be analyzed for kernel identity and actual counter availability in
  the next step. Script status is only an artifact-generation check,
  not a counter validity gate.

## Run (Windows, repo root, activated Conda and initialized CUDA/MSVC)

```powershell
.\benchmarks\run_v3_m2.ps1 -OutputDir "$HOME\Desktop\v3_m2_$(Get-Date -Format yyyyMMdd_HHmmss)"
```

The PowerShell wrapper runs the host tests, 32 timed cases, then 12 NCU
captures, exporting separate raw CSVs and per-case metadata, retaining
each binary report locally. It archives the JSON/CSV/log files (without
large binary reports) even if one or more counter captures failed after
timing. Send the archive for analysis. No changes to engine or weights;
no need to rerun the 48-minute full regression for this benchmark-only
patch. CUDA tests, Windows PowerShell wrapper and profiler runs require
the owner machine.

Docs:
- https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html
- https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html
