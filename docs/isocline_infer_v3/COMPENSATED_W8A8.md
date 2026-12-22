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
