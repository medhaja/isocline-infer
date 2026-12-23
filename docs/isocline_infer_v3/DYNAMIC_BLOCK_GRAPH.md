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
