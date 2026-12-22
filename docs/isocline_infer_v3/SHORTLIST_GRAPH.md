# Screened greedy head with actual FP16 fallback

The shortlist device prototype was 1.88–2.52x faster with observed
greedy parity but uncertain rows in all shapes. Test the original
FP16 direct graph versus two real fallback implementations. Both
use the smoothed INT8 top64 shortlist and original FP16 head weights.
Predeclared tiles: C64 32x128x64, C128/C256 64x128x64 (4 warps, 3
stages); C128 local timings were unstable. No standard graph registry
or production model dispatch is modified.

- Dynamic: capture backbone, shortlist, hidden and mask; after graph
  replay, copy small uncertainty mask to host, recompute the original
  FP16 vocabulary head only for the uncertain rows, scatter results
  into the owned greedy output. No recomputation of the backbone.
- Fixed: include a fixed-size padded fallback in the greedy graph
  (16/32/64 rows for C64/128/256). Select uncertain rows with priority
  top-k, recompute their head scores, and preserve shortlist results
  for clear filler rows. After replay, if uncertainty exceeds the
  capacity, execute the ordinary full-batch FP16 head. This wastes
  some fixed-slot work but removes dynamic subset launches in the
  normal no-overflow path.

Both read the mask once inside executor timing; all actual fallback
compute, synchronization, host overhead, metadata and cache commit
are included. Graph capture and baseline prefill are unchanged.
FP16 weights remain resident, and the same smoothed cached head and
norms are allocated for all arms. Only a scoped benchmark registry
patch after prefill changes greedy computation. Full-logit path
remains original FP16. The two graph entries capture independently;
verify capture count and all per-replay correction counts.

Two reversed orders, fixed independent physical teacher-token histories,
with exact initial FP16 logit probe and all-step observed greedy
parity. Record uncertainty rows, projection rows (including unused
fixed slots and overflow work), full fallback steps, and attribute
mismatches to screen-clear or uncertain rows. >1.05x and <=15% drift
required, and zero greedy differences on both orders for experimental
qualification. This is not broad generation quality or HTTP throughput.
Subset fp16 GEMM can differ numerically from full-batch cuBLAS and
screen guard is empirical; therefore even an experimental pass cannot
establish universal or production correctness. No production flag
or default changed. C256/256 also remains exploratory relative to the
original gathered FP16 reference.

GPU tests exercise the genuine direct graph registry and controlled
uncertainty masks, including no uncertainty, in-capacity correction,
overflow and metadata/input refresh with preserved output ownership.
Pending owner-device CUDA validation.

## Owner-device results (RTX 3060 Laptop GPU, SM86)

At commit 2de8bff8, all 14 tests passed. Mean executor output TPS across
the two reversed orders (12 distinct source windows, 2 warmup + 12 steps):

| Batch/context | Reference FP16 | Dynamic | Fixed |
|---|---:|---:|---:|
| 64/256 | 8008.71 | 7838.64 | 7439.52 |
| 128/256 | 9781.79 | 10565.43 | 10034.58 |
| 256/256 | 12271.67 | 12880.92 | 12570.19 |
| 256/512 | 10582.33 | 10907.22 | 10500.12 |

All tested greedy trajectories matched. Only dynamic at 128/256 passed
both repeat-speed and experimental parity gates. Next experiment:
prune FP16 correction by vocabulary tile before invoking full row fallback.
