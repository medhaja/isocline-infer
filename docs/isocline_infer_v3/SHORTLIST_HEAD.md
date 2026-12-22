# Screened INT8 greedy vocabulary shortlist

The existing direct graph still spends about 2–3 ms in the vocabulary
head at C128/C256. Fused FP16 head yielded small local wins; investigate
integer Tensor Cores and original FP16 rescoring instead.

The prototype dynamically quantizes each FP16 hidden row to INT8 and
prepares raw and smoothed INT8 head weights with per-output scales and
norms. It does not duplicate or modify the tied FP16 embedding weights.
INT8 fused projection computes per-score upper estimates from approximate
dot and norm bound
\(\|x_s\|\|w_s-\hat w\|+\|x_s-\hat x\|\|\hat w\|\).
The bound is inflated by 1% with a numerical guard
0.001*(original norm product + 1). The guard is conservative empirical
engineering, not a formal proof for every FP16 cuBLAS reduction. Finite
normal model inputs only. Select two upper-score candidates per vocab
tile and record the maximum omitted upper score. Select global top 16
or 64 by their upper scores, then directly reduce original FP16 inputs
and weight rows in FP32 and round to FP16. No [batch,vocab] logit tensor
is written by the candidate. Smallest-ID tie handling within the
shortlist. Screen clear only if winner lower estimate strictly exceeds
every omitted and competing upper estimate. Ambiguous choices are flagged,
not silently accepted; there is no fallback implementation in this phase.

Three tile configurations, raw/smoothed, top16/top64, four actual
direct-GQA hidden panels, two bracketed/reversed device graph sweeps.
Time the complete shortlist, rescoring and screen; compare against
cuBLAS FP16 plus argmax (no host sync inside candidate), report peak
additional allocation and all candidate failures. Record observed ID
and score agreement as well as clearance and false clear outcomes.
The observed-parity-only ranking is **not** cleared for deployment.
The separate all-clear ranking requires zero observed mismatches, score
error <=0.03125, no uncertain row on all panels, INT8 MMA PTX and both
stable speedups >1.05x. A successful screen still needs a formal bound
or a safe fallback, diverse quality, full-graph and HTTP qualification.
No production dispatch or non-greedy API changes.

Tests check tied scores (uncertain), single valid tail token, signed INT8
MMA PTX and refresh of input under graph replay. Pending owner CUDA
validation. Even halving head latency would yield a modest full executor
speedup, not an order-of-magnitude gain by itself.

## Owner results (2026-12-22, b2d358a)

8 tests passed. Every candidate reproduced greedy IDs on all four
panels of every shape, and no observed false-clear result. None was
all-clear. Best stable observed-only speedups: C64/256 1.884x,
C256/256 2.396x, C256/512 2.522x. C128/256 observed up to 3.087x
but brackets unstable. Smoothed top64 has relatively low uncertainty:
15/256 at C64/256, 31/512 at C128/256, 63/1024 at C256/256 and
85/1024 at C256/512 for the chosen tile. This supports testing
fallback overhead, not declaring exactness or production readiness.
