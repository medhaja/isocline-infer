# Dynamic-row direct block-table graphs (experimental)

Combine the existing opt-in ragged context bucket with bounded query-row
padding under ISOCLINE_INFER_EXPERIMENTAL_DYNAMIC_BLOCK_GRAPH=1.
The unmodified direct eager path accepts 16..256 actual rows when both
ragged and dynamic flags are enabled. A power-of-two row graph is allowed
only when padded rows <= 1.5 * real rows, and context padding remains
<= 2 * actual logical tokens. The total graph work cap is 131072
row-context positions. Otherwise the direct executor remains eager.
The dynamic graph keys are distinct from exact-row keys.

Use the CUDA FP16 block-size-16 SM86 path, not compressed KV or quantized
weights. Reserve 128 extra blocks outside the request allocator before
any request or capture. Each dummy row uses the offset-zero token in its
own block, writes it before attention, and masks its length to one.
No dummy row enters request commit, scheduler state or returned output.
Real row metadata is refreshed in stable graph-owned tensors; indices
are arange for trusted pure decode. Existing graph ownership and
rollback contracts remain. The scratch reserve adds 24 MiB for the
Qwen2.5-0.5B geometry and transiently duplicates the original KV pool.
All policies are disabled by default; no production profile changed.

The benchmark keeps up to 256 independent physical histories, varies
active rows between 75% and 100% of the row bucket, rotates row order,
pauses/resumes requests, uses fixed teacher tokens and counts only real
timed rows. It compares gathered eager, direct eager and dynamic graph
in both orders. Check every request's committed length, actual block
range, two full/greedy graph captures despite changing row order/count,
real and padded replay counters, full-size probe bitwise parity against
direct eager, and all greedy outputs against both references. Also
report graph speed over direct eager independently of the gathered
baseline; use the same repeated >5% speed gate. Different padded GEMM
shapes can change numerical rounding: zero greedy mismatch is required
for experiment qualification, and not sufficient for production.
Safely skip cases exceeding the conservative pool duplication plus
1536 MiB graph headroom budget; actual peak memory reported.

Synthetic GPU regression exercises real and dummy KV writes, verifies
bitwise isolation of all allocator-visible KV storage, output ownership,
and ineligible graph fallback. No GPU or PyTorch available in the
authoring environment; owner validation remains required.
The benchmark is not request arrival/departure, an HTTP serving
measurement, or a comparison against vLLM/SGLang.

## Owner results (2026-12-23, 1424010)

34 tests passed. All five dynamic cases completed two sweeps with two
captures, 15 replays, 12 padded replays and 13 metadata refreshes in each.
Direct graph TPS ranges: 3920–3947 (C32/256), 7268–7368 (C64/256),
9127–9132 (C128/256), 11336–11412 (C256/256), 8130–8133 (C128/512).
Gathered-control greedy mismatches per sweep: 0, 2, 2, 30, 0 respectively.
Compared to exact-real-row direct eager: 1, 1, 11, 9, 0 respectively.
Only C128/512 passed all experimental gates. These are fixed-teacher
executor TPS; not serving TPS or a vLLM comparison.

The first exact-row direct eager sweep had three 260–415 ms measured
steps, vs 16–22 ms steady state; consistent with cold shape-specialized
compilation but not directly profiled. Its timing gate failed stability
for every case. Do not use those cold ratios as graph speedups.

## Bucket-consistent eager fallback and matched-shape qualification

A separate default-off flag, ISOCLINE_INFER_EXPERIMENTAL_DYNAMIC_EAGER_FALLBACK,
allows a registry-full, otherwise eligible dynamic block batch to use
the exact same padded GEMM/attention geometry as its graph bucket. This
uses temporary graph-style input metadata and the already reserved
scratch blocks, then returns only real output rows. No graph capture,
persistent eager entry or additional KV allocation. Ineligible shapes
and disabled flags keep the previous behavior. The fallback counter
still counts non-graph executions; new dedicated counters separately
report padded eager rows and calls. It does not promise bitwise equality
across different row buckets or against gathered reference.

Run benchmarks.run_linux_dynamic_graph_parity. First discard one complete
exact-row teacher trace to prime every shape in the subsequent timed
trace, then time four arms in both orders: gathered eager, exact direct
eager, matched padded eager (registry capacity zero), dynamic graph.
Compare speed separately against each control. Run a separate full-logit
trace for matched eager and graph, storing a SHA-256 for all real
FP16 logits at every step, plus top1 IDs. Confirm full/greedy consistency
and capture/fallback counters. Any differing hash fails the bitwise
matched-shape gate, even if top1 matches. The original gathered and
exact-real-row greedy gates still apply. This does not constitute
production qualification; GPU tests and benchmark remain pending.

The matched eager timings include temporary metadata setup; graph
timings include static metadata updates and output cloning. This is a
comparison of complete executor paths, not a pure CUDA launch-overhead
measurement. Do not silently discard outliers from measured sweeps.

### Owner matched-shape validation (2026-12-23, 629892e)

37 tests passed. All five cases passed the complete 15-step matched-padded
eager vs graph FP16 full-logit hash gate (8,249 real rows total), including
all greedy outputs and full/greedy consistency. Repeated graph speedups
over matched padded eager: 2.39–2.67x (C32/256), 2.20–2.21x (C64/256),
1.53–1.63x (C128/256), 1.15–1.16x (C256/256), 1.39–1.52x (C128/512).
Peak 11,168.5 executor TPS in this experiment. C128/512 passed all
experimental gates; other shapes still differed vs exact-row or gathered
reference. The warmed C128/512 exact direct eager timing was unstable,
so its graph/eager speedup remains unqualified. No production promotion.
