# Compensated signed INT8 Tensor Core MLP

The previous W8A8 direct graph reached 16692.09 aggregate executor TPS
but failed strict numerical qualification. Investigate higher effective
precision using INT8 residual digits, keeping integer tensor-core dots.
The scheme is not ordinary W8A8 storage: it retains a second INT8 weight
matrix, so both-digit weights occupy two bytes/element plus scales.

For each scaled activation row and smoothed weight output row, quantize
v=x/scale into primary digit q=round(v), residual
r=round(254*(v-q)); both are signed [-127,127]. One-sided compensation
includes either rA*qW or qA*rW. Two-sided compensation computes
qA*qW + (rA*qW + qA*rW)/254; omit the second-order rA*rW/(254^2).
Scales are applied in FP32 and cast once to FP16. Integer accumulators
are bounded: with K<=4864, the sum of the two cross terms is under
157 million (within signed INT32 range). Fused gate/up holds two main
and two correction accumulators, rounds both FP16 projections and SiLU
before multiplication. No expanded FP16 weight tensor in the hot path.

Compare activation-only, weight-only and both corrections using three
tile configurations in gate/up and down. Controls are the previously
measured fused ordinary W8A8 and torch._int_mm; the FP16 reference is
cuBLAS and native SwiGLU. Compile candidates before the first reference
bracket and warm it, then run reversed sweeps on two real activation
panels at layers 0/12/23. Report all errors, GPU timings and resource
failures; no exception-driven production fallback.

A locally promising candidate needs >1.05x against the faster stable
FP16 reference in every sweep, <=25% of the control's downstream MLP
relative RMSE, <=0.25% absolute relative RMSE, <=1% worst row RMSE and
cosine >=0.9999 on every panel. This is only a *local* selection rule;
the original full-model diagnostic gate remains unchanged. A successful
local candidate still needs full-model graph timing, held-out quality,
and deployment validation. No changes to the inference engine dispatch.

GPU tests verify digit reconstruction including all-zero rows and tails,
the cross-term formula against explicit FP32 integer products, improved
error, emitted signed integer MMA PTX and graph input refresh.

## Owner results (2026-12-22, 0bae7e8)

13 tests passed; all candidates executed. The two-sided compensated gate
reduced maximum local downstream MLP relative RMSE from 2.022% to 0.052%
at C128/256, 2.028% to 0.044% at C256/256, and 2.184% to 0.049% at
C256/512. C128/256 32x64x64 (4 warps, 3 stages) passed the local gate
with 1.313–1.334x speedup; 64x64x64 passed with 1.283–1.320x.
C256 gate reference brackets exceeded the 15% drift threshold, so
neither width-256 case is qualified despite observed improvements.
The accurate compensated down projection was slower than FP16 in every
case. No down candidate passed the local speed-and-error gate.
The next experiment compares compensated gate-only with fused FP16
gate-only, leaving down FP16. No full-model claims yet.
