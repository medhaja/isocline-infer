# Ragged direct paged attention CUDA graphs on SM86

The original direct GQA executor admits only equal histories at
C64/C128/C256 (experimental wide flag separately permits 384/512).
Real serving has variable prompt and decode lengths. Enable an
additional opt-in ISOCLINE_INFER_EXPERIMENTAL_RAGGED_BLOCK_GRAPH flag,
with existing direct GQA settings. Plain FP16 Qwen2.5-0.5B, block size
16, single-token scheduler-marked decode, exact C16/32/64/128/256 batch
rows, existing histories 2..512 including the appended token. Pad
context table to 64/128/256/512; bound padded work to 131072 logical
token positions and at most twice actual lengths. No padded query
rows, no extra KV allocation, no change to allocator/COW semantics.
Other geometries use the original dispatch. Defaults remain unchanged.

Pad table IDs with -1; the existing direct kernel masks each load by
the actual logical length and valid physical block ID. Segment read
slots expose only real physical indices, preserving the original
fallback contract. A single small host tensor supplies token IDs,
positions, writes, output indices and table, with lengths derived on
device. The graph key is exact rows and context bucket, and all input,
table and length tensors are copied into owned static storage each
replay. Outputs retain independent clone ownership. Registry misses
remain direct eager; no exception-driven fallback.

Test mixed real source contexts from half to full context, 12
independent source histories, physical replicas (not shared prefix
blocks), fixed teacher tokens, reordering each decode step, same
context bucket throughout. Compare gathered original control (normal
graph for C16/32, bounded gathered eager above C32), direct ragged
eager and direct ragged graph in reversed orders. Time complete
executor calls, verify two graph captures, expected replay/metadata
updates, same-width direct eager/graph bitwise initial full-logit
probe and all greedy steps, original gathered numerical diagnostic
and greedy parity. Existing repeated >5% speed gate unchanged.
All arms reserve identical conservative max-context pool, graph
headroom and actual peak memory reported. Failure/skip evidence retained.

This is not HTTP serving, variable batch-size graph reuse or a
scheduler throughput claim. Real request turnover, mixed prefill,
short/long ragged graph dispatch and end-to-end customer workloads
remain separate qualification milestones. The flag is not a release
profile setting. No production defaults modified.

## Owner GPU evidence (2026-12-23)

Six tests passed on RTX 3060 Laptop SM86. Both sweeps of all six
fixed-row, ragged-context cases completed. The initial direct eager
vs direct graph probe was bitwise exact and greedy traces matched in
all cases. Direct graph vs gathered control had zero greedy differences
at C32/256, C128/512 and C256/512, with repeated speedups of about
1.58x, 3.33x and 3.85x respectively. C64/256, C128/256 and C256/256
had greedy differences in both sweeps; they are not quality-qualified.
Peak synchronized executor TPS was 12660.37 (C256/256), not HTTP
serving throughput. No promotion to default.
