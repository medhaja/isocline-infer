# G32 MLP selective experiment (2026-12-21)

Hardware: RTX 3060 Laptop SM86, Ubuntu 22.04, CUDA 12.6, PyTorch 2.7.0+cu126.
Model: Qwen2.5-0.5B-Instruct; 128-token prompts, 32-token fixed-history
generation, and independent 992 actual-token NLL comparisons.
Source commit 78fba8598dbec6f17e67e701063b637846a667cb.
Evidence archive: g32_mlp_selective_20261221_185317.tar.gz (local benchmark
artifact, not bundled in the repo). SHA256: `29b70dafbf2a37712dcd7e40e73991e7b61aee336a72a0060b256c24869f280a`.
12/12 correctness tests passed.

All-layer G32 MLP failed the original quality gate. Calibration-only
single-projection sensitivity ranking produced two repeat-qualified C4 masks:

| Mask | Gate/up layers | Down layers | Min two-sweep speedup | Max relative RMSE | Min cosine | Delta NLL |
|---|---|---|---:|---:|---:|---:|
| p12 | 0–8, 10 | 2, 3 | 1.07948 | 0.10737 | 0.99454 | +0.01257 |
| p6 | 0–5 | none | 1.04162 | 0.06961 | 0.99792 | +0.00436 |

p12 reached 741.34 aggregate warm-executor decode tokens/s in its first
sweep, 737.12 in its second. This is not HTTP serving TPS. C16 p6 and C32
p4 passed numerical/NLL gates but failed the repeat timing gate; C32 p8
failed numerical quality. No serving default changed. These results do not
qualify mixed-width request histories or model generalization.

Next experiment: native W8A8 with exact integer accumulation, direct
activation-to-MMA fragment quantization, and Split-K for long-K narrow
projections. The kernel must be bitwise equal to Triton W8A8 and an independent
FP64 integer-dot oracle before timing. For shapes currently dispatched to
FP16, W8A8 still needs full-model quality validation.
