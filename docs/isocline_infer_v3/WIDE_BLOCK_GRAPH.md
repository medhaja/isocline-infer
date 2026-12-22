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
