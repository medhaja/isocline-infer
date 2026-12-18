# Isocline Infer V2-M6B: lower-right SDPA and compressed-KV guard

> Historical milestone notes. The current repository already includes these changes. Do not reapply the old patch-installation commands; original hash-bound installers are archived under `history/v2_pre_rebrand/patches/`.

Requires the installed M6A patch. This is an opt-in experimental prefill
improvement. Existing reference, auto and tiled modes are preserved, as is
the default reference attention. Pure decode and CUDA Graph routes are
unchanged.

- ISOCLINE_INFER_PREFILL_ATTENTION=guarded: exact dense FP16 PagedKVCache uses M6B.
  Other cache classes (including all quantized subclasses) use the original
  grouped attention for every chunk, including initial chunks. This prevents
  small attention differences from changing later compressed KV writes.
- ISOCLINE_INFER_PREFILL_ATTENTION=suffix: experimental; tries M6B on all cache
  formats and should not be used as a release setting for compressed KV.
- Dense square Q/K uses the existing M6A auto strategy. Rectangular chunks
  (at least 32 queries) try PyTorch's public causal_lower_right bias with
  compact GQA, in a Flash-only SDPA scope. Success is labelled lower_right_sdpa
  rather than assuming the backend; CPU-side ATen profiler operator names in
  the microbenchmark independently verify FlashAttention dispatch.
- On recognized unsupported conditions, fall back to query-tiled reference
  without enabling math SDPA. A bounded cache avoids repeated failed probes.
  Unexpected CUDA errors and OOM are not hidden.
- Single-token paths remain on the previous attention code. No native build.

## Run

From repo root:
    python apply_prefill_m6b.py --check
    python apply_prefill_m6b.py
    python -m pytest tests/test_prefill_attention_m6a.py tests/test_prefill_policy_m6b.py -v
    python -u -m benchmarks.benchmark_prefill_policy_m6b

The benchmark measures 5 rectangular attention shapes vs reference and M6A;
also tests 4 model workloads (including holdout) for FP16 / mixed KV.
Model gates: <=2% relative logit RMSE, exact checkpoint top-1,
>=95% mean top-5 overlap and exact eight-token greedy continuation.
Compressed guard also requires bitwise exact checkpoint logits and proof
that the reference guard was used. Unguarded mixed results are diagnostic
only, regardless of their quality. The model times are packed-prefill
executor times; eight-token decode checks are not timed. Memory measures
additional peak PyTorch allocated bytes, not total GPU use. Profiler probes
run outside timing. No equivalence claim on unseen prompts.

Send v2_m6b_tests.log, v2_m6b_benchmark.log and v2_m6b_summary.json.
