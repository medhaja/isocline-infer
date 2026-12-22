# High-batch W8A8 direct-graph experiment

Test if the measured local W8A8 MLP speed translates to the complete
direct-block executor. All 24 layers have separate smoothed integer
caches built once outside the model: packed gate/up using the 64x64x64
fused INT8 GEMM and down using torch._int_mm + scaled FP16 epilogue.
Three profiles hold cache footprint, FP16 prefill, attention, output
head, KV dtype and teacher tokens constant: original FP16, W8A8 gate/up
only, W8A8 gate/up and down. FP16 weights are retained deliberately.

This benchmark does not widen block-table model eligibility. An explicit
context temporarily overrides MLP forward only after an ordinary direct
executor seeds its FP16 physical KV histories, then restores forward
after the graph is released. It rejects unsupported input geometry and
checks each layer's captured host call count (six for two graphs, three
for an all-logit graph). No implicit fallback, no weight updates, no
release profile or server changes.

Both timing orders use independently rebuilt histories with two warmups
and eight measured steps by default. Compare aggregate executor TPS and
peak GPU allocation, require >1.05x in both orders and <=15% reference,
candidate and ratio drift. A separate untimed run computes all-logit
quality across every decode step: full vocabulary on each distinct
source row and top1, margin and actual-label NLL across all physical
replicas. Quantization does not waive the original strict diagnostic
gate. Both timing probes and the all-step diagnostic must pass before
any experimental qualification. Results are not independent broad
task-quality evidence or HTTP throughput.

Memory budget includes resident quantized caches in free-memory check.
Cases that cannot fit will be recorded as skipped, not extrapolated.
No GPU validation yet; run focused tests and benchmark on the owner
machine. C256/256 is exploratory even if this local comparison passes:
the original direct attention comparison did not qualify that case.
