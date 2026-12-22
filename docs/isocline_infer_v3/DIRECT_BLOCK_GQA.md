# Direct block-table GQA: initial FP16 executor integration

Owner evidence (2026-12-22, SM86 RTX 3060 Laptop, CUDA 12.6):
the isolated 8-warp prototype achieved approximately 10.1–11.3x
against bounded gathered GQA in the five C64/C128/C256, 256/512
microbench cases. The diagnostic on model-generated KV passed FP16
direct attention, while W8A8 failed the strict logit gate despite
graph replay being bitwise identical to matched padded eager.
No serving throughput or cross-engine win follows from these results.

The new path is **off by default**. Set
`ISOCLINE_INFER_BLOCK_TABLE_GQA=1` together with packed metadata,
compact decode metadata, vectorized decode, legacy attention and no
batched/cold-prefill graphs. The executor admits only ordinary FP16
Qwen2.5-0.5B projections, SM86, the FP16 PagedKVCache, block size 16,
equal logical lengths, explicit single-token decode, C64/128/256 and
width <=512. Other cases keep existing dispatch. Dense integer slot
metadata remains available for the ordinary reference path; the direct
kernel does not gather dense K/V. No exception-driven CUDA fallback.

The new benchmark runs actual executor decode in AB/BA order against the
compact gathered eager control (bounded chunking for large batches).
It seeds real, independent text prefixes and physically replicates the KV
histories without block sharing. Checks include one full-vocabulary
logit/NLL probe per arm, greedy parity on every fixed-token warmup and
measured step, expected metadata activation, allocator cleanup, and two
throughput ratios. Quality gate: zero probe top-1 or greedy differences,
relative RMSE <=0.01, cosine >=0.9999, absolute mean NLL delta <=0.01.
Speed gate: both ratios >1.05 and ratios within 15% of one another.
Independent prefix count defaults to 12, regardless of batch size.
These are diagnostic gates, not broad task quality. Results are executor
decode throughput (not HTTP serving, prompt throughput, or free-running
generation); prefill and CPU output transfer are excluded.

Pending owner GPU qualification; no release profile change. Follow with
direct block-table graph capture and then re-evaluate W8A8 quality separately.

## Owner executor results (2026-12-22)

Commit `5a2501b`, 12 independent real text prefixes replicated to distinct
physical histories, 2 warmups and 8 timed fixed-teacher steps, both AB and BA.
All 27 integration/regression tests passed. These are aggregate executor
decode TPS, not HTTP or a matched competitor baseline.

| Rows/context | Gathered TPS range | Direct TPS range | Speedup range | Full greedy parity |
|---|---:|---:|---:|---|
| 64/256 | 3176–3176 | 3773–3873 | 1.19–1.22x | fail (5/640 per order) |
| 128/256 | 4664–4687 | 6489–7101 | 1.39–1.52x | pass |
| 256/256 | 5070–5105 | 11631–11879 | 2.28–2.34x | fail (21/2560) |
| 128/512 | 2937–2945 | 7207–7270 | 2.45–2.47x | fail (10/1280) |
| 256/512 | 2820–2826 | 10254–10311 | 3.64–3.65x | pass |

All first-step logits passed the numerical probe, but that is insufficient
to certify the following steps. In particular the C256/256 maximum is not
quality-qualified. Do not globally enable the direct path on this evidence.

## Experimental exact-size direct graphs

With both direct flags enabled (`ISOCLINE_INFER_BLOCK_TABLE_GQA=1` and
`ISOCLINE_INFER_BLOCK_TABLE_GQA_GRAPH=1`), graph metadata reuse and
high-concurrency graphs enabled, padded graphs and fused dense graph
metadata disabled, the trusted direct batch can capture the same attention
kernel with an exact row count and exact block count. This permits C256/512
without lifting the dense-gather cap. Captures own static copies of inputs,
positions, writes, output indices, physical block tables, and lengths.
Replays refresh only these tensors; no dummy rows or scratch cache. A graph
registry miss returns to direct eager, not gathered attention. Regular
graphs and default dispatch are unchanged; this remains FP16 only.

Run `run_linux_direct_block_ablation --mode graph` to compare direct eager
vs direct graph AB/BA, with two warmups and eight timed steps. A graph must
replay every expected decode, capture exactly one full-logit and one
greedy graph, and achieve bitwise equality of the full-logit probe and
zero greedy mismatches. Speed and graph memory/capture costs are reported
separately. A graph parity pass does **not** qualify direct attention
against the original FP16 gathered path.

Run `--mode margin --cases 64:256 256:256 128:512` to inspect all eleven
teacher-forced full-logit steps on independently updated real histories.
Record actual-label NLL, reference and candidate top-two margins at flips,
and distinct source/step pairs (replicated rows are not independent evidence).
No throughput claim, and no relaxation of the existing parity gate.
Graph integration and this diagnostic still require owner GPU validation.

## Owner direct graph and margin results (2026-12-22)

Commit `73243f3`; 31 tests passed. Each graph reproduced the direct eager
full-logit probe bitwise and all fixed-teacher greedy steps in both orders.

| Rows/context | Direct eager TPS range | Direct graph TPS range | Speedup range |
|---|---:|---:|---:|
| 64/256 | 3942–3951 | 8027–8093 | 2.03–2.05x |
| 128/256 | 7259–7288 | 9820–9935 | 1.35–1.36x |
| 256/256 | 11619–11675 | 12192–12228 | 1.047–1.049x |
| 128/512 | 7090–7178 | 8675–8705 | 1.21–1.22x |
| 256/512 | 10090–10103 | 10549–10562 | 1.044–1.047x |

The C256 graph speedups missed the existing >1.05x threshold.
C256/256 and the other two originally failing direct-vs-gathered shapes
remain unqualified against strict greedy parity; graph parity is a
different criterion. All three had one distinct source/step mismatch
on the 12-source fixture (5, 21, 10 replicated rows, respectively).
Max reference margins were 0.015625, 0, 0.015625; mean actual-label NLL
deltas were -0.000405, -0.000254, -0.000761. This supports a near-tie
interpretation, not a broad model quality claim. No gate change.
