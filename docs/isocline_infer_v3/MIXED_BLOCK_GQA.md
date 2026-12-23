# Direct GQA for a decode prefix inside mixed eager batches

Opt-in ISOCLINE_INFER_EXPERIMENTAL_MIXED_BLOCK_GQA=1. Requires the existing
trusted FP16 SM86 Qwen2.5-0.5B direct block-table executor policy and
ragged metadata support. The scheduler's ordered mixed batch has a
leading set of explicit single-token decode items followed by prefill
items. The mixed planner admits only the existing ragged row/context
geometry, with at least one multi-token prefill item. An out-of-order
decode or all-single-token mixed batch retains the original path.
Unsupported models, cache formats, and default settings remain unchanged.

The normal packed batch metadata retains all original tokens, positions,
read slots and output indices. Append the validated decode physical
block table (sentinel -1 padding) and logical lengths to the same
host-to-device metadata tensor. Keep this separate from the pure-decode
graph metadata: a genuine mixed batch is never graph-captured.
All projected QKV positions are written exactly once before attention.
Compute the leading historical decode queries together using the existing
direct GQA kernel; contiguous query strides avoid specializing on every
different mixed prefill token count. Remaining prefill segments use
their original cold or historical attention path. Concatenate in original
order before the same packed output projection. Norm, MLP, vocabulary
projection, scheduler, cache ownership and commit semantics unchanged.

GPU numerical regression uses a real Attention module with independent
physical blocks, ragged decode rows, cold/historical prefill and a
one-token prefill tail. Requires finite output, bitwise equality of
prefill output and all written/untouched KV storage, and <=1% relative
RMSE for the new decode attention prefix vs the scalar reference.
CPU tests verify logical slot mappings and no pure graph metadata.
No claim of bitwise equality of the new attention arithmetic itself.

Run benchmarks.run_linux_dynamic_scheduler --mixed-ablation for a 2x2
test: dynamic, isolated, mixed, mixed_isolated. Real same-workload
warm and measured waves, reversed order, same graph registry limits.
Measure end-to-end scheduler output TPS, mixed steps/rows activated,
executor seconds per step kind, graph coverage and latency. Require
activation, full request accounting and same schedule for comparisons
with the same isolation setting, strict sequence parity plus existing
speed/latency gates. Retain free-running divergences and failed
qualification; speed alone is not a release decision. A real user
GPU test is still required. No default or HTTP profile changed.
