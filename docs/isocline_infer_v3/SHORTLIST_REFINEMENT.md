# Tile-screened FP16 correction in the direct greedy graph

The previous dynamic fallback rescored an entire vocabulary for every
uncertain row. Retain the maximum INT8-derived upper estimate of each
vocabulary tile and the shortlisted winner's lower estimate. For each
16-row by 128-token tile, execute FP16 tensor-core correction only when
at least one uncertain row may have a contender, and always rescore its
current winner tile. Preserve omitted-tile estimates; check the refined
winner against all remaining competitors and omitted upper estimates.
Keep originally clear rows untouched and use the existing dynamic
full-vocabulary FP16 subset fallback for all still-uncertain rows.

Compare reference FP16, previous dynamic fallback and refined fallback
using the same two reversed trial orders, exact initial FP16 probe,
and zero observed greedy mismatches across physical teacher histories.
Report initial/final uncertainty, active/total refinement CTAs, final
FP16 fallback rows, peak memory and executor throughput. The refinement
launches, reduction, report transfer and final fallback are timed.
Improvement is not assumed: masked CTAs still launch; extra temporary
traffic and sparsity across rows may outweigh weight-load savings.
The same 5% minimum repeat-speed gate applies against FP16; additionally
inspect paired speed against the existing dynamic fallback.

GPU tests cover pruned tiles, equal-score ambiguity, tail dimensions,
winner changes, integer-index tie breaking, FP16 MMA instructions,
and CUDA graph refresh. Host tests check refinement accounting.
Original shortlist bounds are empirical, not mathematically certified
for arbitrary inputs or cuBLAS implementations; subset FP16 can also
produce different rounding. Zero observed mismatches is not a proof.
No production dispatch or runtime flags change; no HTTP serving or
competitor throughput claim. Await owner-device SM86 validation.

## Owner results (2026-12-22, b060847)

All 17 tests passed. Mean executor output TPS, two reversed orders:
| Batch/context | Reference | Dynamic | Refined |
|---|---:|---:|---:|
| 64/256 | 7985.76 | 7802.63 | 8003.70 |
| 128/256 | 9865.99 | 10704.03 | 10768.09 |
| 256/256 | 12238.41 | 12719.62 | 12712.06 |
| 256/512 | 10573.19 | 10827.81 | 10788.78 |

All observed greedy trajectories matched. At C256/256, per order
321 initial uncertain rows fell to 129; 3856 of 265888 refinement
CTAs active. Only C128/256 passed both experimental repeat-speed and
quality gates against FP16; refinement was only marginally faster than
dynamic. Keep both opt-in. Pivot to wider batches and measure capacity
and utilization before further head tuning.
