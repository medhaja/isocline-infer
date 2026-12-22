# High-precision gate/up: full direct-graph ablation

Compare three matched arms:
- original two cuBLAS FP16 projections + native SwiGLU;
- fused FP16 Tensor Core gate/up + SwiGLU;
- two-sided compensated INT8 Tensor Core gate/up + SwiGLU.

Every arm uses FP16 down projection, attention, KV, prefill, and vocabulary
head. Both candidates use all 24 layers. Prepare frozen, storage-aliasing
packed FP16 gate/up weights with the existing opt-in benchmark helper;
keep the additional two-digit cache resident even in the reference arm.
No permanent inference dispatch changes. Use existing post-prefill scoped
MLP override and release each graph before restoration. Verify weight
identity/version and per-layer capture counts. No fallback in this experiment.

Predeclared tiles are selected from owner measurements. C128 compensation
uses 32x64x64, C256 uses 64x64x64, both 4 warps and 3 stages. Fused FP16
uses 32x64x32 at C128 and 64x64x32 at C256 (4 warps, 3 stages).
C256 local measurements were unstable; C256/256 is also exploratory
against gathered reference. Do not reinterpret this as deployment approval.

Independent AB/BA-style reversed timing arms use the same 12 sources and
physically independent KV histories. Separately compute full logit quality
over every teacher decode step for each distinct source row and top1/margin/
actual-label NLL on every replica. Keep existing strict gate and repeat
speedup >1.05x with <=15% drift. If neither profile meets both criteria,
do not deploy. Even passing requires additional held-out and HTTP tests.

The cache uses two INT8 digits per compensated weight plus scales; no
compressed two-byte storage advantage compared with FP16, and original
FP16 is retained. GPU tests must validate graph replay and stale weight
detection on the owner device. No release-profile changes.

## Owner results (2026-12-22, 6acda56)

17 tests passed. Average of two executor trials:

| Rows/context | FP16 TPS | Fused FP16 | Compensated |
|---|---:|---:|---:|
| 128/256 | 9988 | 10321 | 10121 |
| 256/256 | 12181 | 12749 | 12848 |
| 256/512 | 10620 | 10928 | 11016 |

All timing ratios were stable but none cleared >1.05x in both orders.
Fused FP16 passed the strict diagnostic on C128/256 and C256/512;
compensated passed C256/256 (still exploratory against gathered attention).
Both delivered ~0.43–0.47% maximum logit relative RMSE; other cases
had one distinct-source greedy flip. None passed both speed/quality.
No dispatch promotion. Prioritize a new bottleneck instead of repeating
similar MLP microbenchmarks.
