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
