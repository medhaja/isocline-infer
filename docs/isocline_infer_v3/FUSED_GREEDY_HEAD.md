# FP16 vocabulary projection + greedy selection experiments

The validated direct GQA path means launch overhead is no longer the main
high-batch cost: direct graph vs direct eager is only about 4–5% at C256.
The Qwen2.5-0.5B output head multiplies hidden size 896 by vocabulary 151936.
A C256 FP16 full-vocabulary output alone is about 74.2 MiB; the standard
greedy path writes and rereads it although only one ID per row is returned.

Two prototypes, isolated from serving:
- FP16 Tensor Core tiled projection (FP32 accumulation), round scores to
  FP16 before taking tile winners, then reduce winners across the vocabulary.
  The intermediate stores are FP16 winning scores and int32 IDs, not logits.
- cuBLAS FP16 projection followed by a two-stage tiled argmax. This leaves
  the reference projection unchanged and tests whether selection alone is
  costly. Ties resolve by smallest vocabulary index on both paths.
Both assume finite FP16 scores; no NaN semantics are promised. The fused
projection may have different arithmetic/reduction order than cuBLAS.

Run `benchmarks.run_linux_greedy_head` on the owner SM86 machine.
It profiles the full fixed-history decode graph, the backbone/selection
graph, the projection graph, and argmax alone. These independent
device-only timings are not additive and do not include the serving host.
Two real activation panels from separate fixed teacher-token steps are
captured using the original Qwen weights and direct block GQA. Each candidate
must match all IDs on both panels; fused winner scores must differ by at most
0.03125 and provide FP16 MMA PTX; tiled argmax scores must be exact.
Bracket the candidate times with the cuBLAS+torch.argmax reference in
both forward and reverse candidate orders. Rank only candidates with
stable brackets (<=15% drift) and both speedups >1.05. Accuracy failures
can be timed for diagnosis, never ranked. Tests exercise integer-exact dot
products, partial tiles, ties, and changing graph inputs.

This is a kernel qualification experiment, not a production dispatch
change or full-model quality qualification. Future integration should
retain the exact full-vocabulary API and non-greedy path unchanged.

## Owner results (2026-12-22, commit `7feda9b`)

All 17 tests passed. All tested candidates matched the reference IDs and
winning FP16 scores on both text-derived panels per shape. Only C64/256
(fused 32,128,64,4,3; minimum 1.107x) and C256/512 (fused 64,128,32,4,3;
minimum 1.058x) cleared both timing brackets. C128/256 had a 19.6% reference
drift in the first bracket; C256/256 had no repeat-qualified winner.
Do not promote those two shapes based on one faster sweep.

| Rows/context | Backbone graph ms | Full greedy graph ms | Head only ms | Argmax only ms |
|---|---:|---:|---:|---:|
| 64/256 | 6.394 | 7.607 | 0.985 | 0.076 |
| 128/256 | 9.509 | 12.223 | 2.133 | 0.137 |
| 256/256 | 15.717 | 19.617 | 2.922 | 0.248 |
| 256/512 | 18.973 | 22.709 | 3.003 | 0.248 |

Independent device graph timings (not additive). Backbone accounts for
roughly 80% of elapsed model graph time at C256. Prioritize backbone
projection/activation optimization before integrating the two small
head-kernel winners; the head prototype remains separate.
