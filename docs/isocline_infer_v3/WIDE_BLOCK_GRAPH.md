# Wider direct-block FP16 CUDA graphs

The owner-device direct graph reaches roughly 12.2k aggregate executor
TPS at 256 rows/256 context. Test additional batch utilization at
384 and 512 rows, bounded to context <=256 and <=131072 live tokens.
The latter is the existing 256x512 token ceiling, not a VRAM guarantee:
the vocabulary head and activation matrices scale with batch width.

An explicit off-by-default ISOCLINE_INFER_EXPERIMENTAL_WIDE_BLOCK_GRAPH
flag makes the two additional widths eligible alongside existing direct
GQA settings. Plain FP16 Qwen2.5-0.5B, SM86, block size 16, uniform
single-token decode, legacy attention, no graph padding, unchanged
physical KV ownership and graph registry. The dense/gathered high graph
caps are untouched. Unflagged wider direct kernels and graph keys reject.
No release profile changes. The flag is experimental, not a serving
configuration recommendation.

The benchmark uses the original FP16 head and backbone to isolate batch
width. For each context 128/256, benchmark all three widths in forward
and reversed order; within each width reverse eager/graph too. All
arms rebuild physically independent caches from the same 12 source
histories and teacher tokens. Existing memory admission accounts for
KV pool and reserves 1.5 GiB headroom for graphs. Report actual peak
allocated/reserved memory; budget skips are retained, not extrapolated.
Actual allocation or CUDA failures stop the experiment with partial report.

Require same-width graph and eager initial probe bitwise parity and
every greedy token match. Larger graphs are compared with the matching
256-row graph trial: initial logit diagnostics on distinct sources and
absolute greedy parity on all physical rows, including extra replicas
mapped back to an identical source. Require >1.05x in both orders and
<=15% drift for comparative scaling qualification. Matched graph/eager
correctness is not equivalence to the original gathered attention
reference. Cross-width differences can be caused by cuBLAS reduction
order; do not waive strict greedy parity.

These are executor decode TPS on replicated independent histories,
excluding prefill, HTTP, and output transfer; not free-running
generation, competitor comparison, or production-ready capacity.

## Owner results (2026-12-22, c5e0d5a)
23 tests passed. Graph throughput, mean across two reversed trials:
| Rows/context | Mean TPS | Peak allocated MiB |
|---|---:|---:|
| 256/128 | 13321.76 | 1768.25 |
| 384/128 | 13325.76 | 2111.46 |
| 512/128 | 13670.68 | 2450.91 |
| 256/256 | 12231.58 | 2249.77 |
| 384/256 | 12212.38 | 2784.98 |
| 512/256 | 12556.81 | 3316.44 |

Peak 13703.30 TPS. All same-width eager/graph probes and greedy steps
matched; wider cross-width parity failed for 512/128, 384/256, 512/256
(one distinct source/step each order, 43/32/43 physical replica
mismatches, respectively). No wider configuration passed the scaling
gate; 512 rows only improves aggregate TPS ~2–3%, even with VRAM headroom.
Batch-size saturation alone does not establish the exact GPU bottleneck.
Retain opt-in; next investigate MLP quantization cost/accuracy.
