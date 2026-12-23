# V3 direct tiled prefill in mixed batches (experimental)

Owner audit bf43220: 17 tests passed, canonical hashes matched the prior
dynamic scheduler on both cases. Across 11,906 same-history decode rows,
fused8 had 7 top-1 disagreements, fused4 9, gathered 7, staged32 11.
All 740 prefill logits were bitwise equal across alternatives; all decode
disagreements had reference top-two margin 0 or 0.015625. This supports
rounding sensitivity, not proof of general task quality. None is exact.
Keep native mixed decode opt-in and fixed to fused8 for this ablation.

C128/512 second sweep had 6.804s mixed execution vs 1.407s pure decode,
0.136s pure prefill. Mixed steps contained 64,664 prompt tokens and 9,064
decode rows. Avoid the separate gather/causal attention launch sequence
per historical or cold prefill segment in each layer.

New guarded path: ISOCLINE_INFER_EXPERIMENTAL_MIXED_PREFILL=1 is required
in addition to the existing trusted native mixed FP16 SM86 path. Only
its explicit prefill suffix is eligible. Context <=512, append <=128,
total suffix <=2048 tokens, 16-token physical blocks. No change to pure
decode, pure prefill, quantized model, scheduler, or graph policy.
One host plan appends a physical table, (packed start, past, query length)
descriptors, and 16-query tile descriptors to the existing metadata tensor.
Every layer writes new K/V as before, runs unchanged mixed decode, then
one direct prefill kernel. Each CTA owns one query head and a single
request-local query tile, masks invalid/padded/future K/V, preserves
legacy FP16 score/probability rounding stages, and scatters directly to
its nonoverlapping packed output span. No dense KV gather or cross-request
attention. Not online softmax; capped key buckets 64/128/256/512.

Tests: host planner bounds, packed views, GPU causal and request isolation,
numerical RMSE, unchanged decode results and exact cache writes. Actual
GPU compilation, resource use, performance and logits still need owner
validation. No silent fallback from an activated direct prefill kernel.

Use --mixed-prefill-ablation with 32:256 64:256 128:512. Two reversed
sweeps, same real workload and mixed decode path, warm whole workload
before measuring. Verify activation counts, matching schedule, repeat
and cross-arm exact generation, latency, and stability gates; no HTTP
or production qualification. Even a candidate matching the existing
mixed control still inherits the previous mixed-decode numerical
qualification limitation. Do not compare this scheduler TPS with the
16,692.09 teacher-forced W8A8 decode-executor peak.
