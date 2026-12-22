# Groupwise signed INT8 with optional one-sided compensation

High-batch ordinary W8A8 gate/up and down increased executor TPS but
failed the strict full-model logit gate. Two-sided residual compensation
greatly reduced local errors, yet did not yield qualified full-model
speed. Investigate finer K-axis scales rather than a third dot product
for every group.

For each K group G in {32,64,128,256}, quantize a row's activations and
each output-row's weights to signed symmetric INT8 using independent
maximum-absolute scales. Tail values masked. Accumulate each group's
dot product into signed INT32 (G <=256, max magnitude <=4,129,024),
dequantize using both per-group scales, and sum into FP32. For optional
one-sided compensation, residual digit is round(254*(x/scale-q)), and
add the activation OR weight cross term divided by 254 before scaling.
Two integer MMA products per group rather than three; the opposite
operand's error is not corrected. No exact-FP16 equivalence promised.
Fuse both projections with shared A and the existing FP16 SwiGLU
rounding stages. Smoothing can be enabled or omitted; raw group64
is a predeclared control. Smoothed weights are prepared offline.
Quantization, scale loads, integer MMA, compensation and FP16 epilogue
are included in each graph event measurement.

Use the existing real activation panel harness (two teacher steps,
layers 0/12/23, C128/256, C256/256 and C256/512). Each candidate runs
both orders with bracketed cuBLAS stage reference and ordinary smooth
W8A8 control. Report stage and downstream MLP error, memory, timings,
and incomplete/failed candidates. Local joint gate is unchanged:
>1.05x in every stable sweep, <=25% ordinary W8A8 downstream RMSE,
<=0.25% max downstream relative RMSE, <=1% worst-row RMSE and cosine
>=0.9999. Group scales add reduction, extra scale reads and FP32
updates; compensation may be slower than FP16. No result assumed.

GPU tests: per-group scale/tail/zero and signed-extreme correctness,
explicit integer dot and compensated formulas, fused gate output,
signed integer MMA PTX, CUDA graph refresh. Host tests cover candidate
names and joint ranking. Only local kernel trials, not end-to-end
TPS or deployment proof. Full-model strict parity and downstream
serving experiments are required before dispatch changes.

## Owner results (2026-12-23, de74207)

All 18 tests passed; 360 candidate stage/sweep/layer trials executed
across three cases (10 candidates x 2 stages x 2 sweeps x 3 layers x
3 cases, including controls; all successful). No candidate
passed joint local gates. C128/256 gate group128 plain was 2.17–2.28x
with maximum local downstream relative RMSE 1.226%; group64 activation
compensation was 1.528–1.570x with 0.720% RMSE. Group32 plain yielded
0.910% RMSE at ~1.4x. Down group256 plain was 2.028–2.056x versus FP16
but had 2.000% max downstream relative RMSE. All failed the strict
0.25% error threshold. C256 gate reference brackets were unstable:
four of six stable at context256, three of six at context512.
Do not integrate these quantized paths. Focus next on real-serving
eligibility: ragged direct block-table graphs rather than uniform only.
