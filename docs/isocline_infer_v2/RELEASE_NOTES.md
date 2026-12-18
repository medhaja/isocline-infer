# V2 release candidate notes

> Historical validation predates the namespace migration. The evidence below is unchanged; the post-rename regression passed and all seven serving profiles passed at least once, with intermittent 3B startup failures still unresolved. See the V2 rebranding guide for the fresh validation.

## Status
M9 regression and selected benchmark matrix execution completed. M10 is an
additive release/documentation patch, not a production security certification.
Existing global engine defaults remain unchanged. The release candidate is
ready for owner review: all seven launcher profiles passed on the local GPU
across the initial run and one isolated retry. The 3B initial startup failed;
its isolated retry succeeded, and the cause of the initial failure was not
established. A release tag is not created automatically.

## Recommended controls
Use FP16 for the 0.5B baseline. Use adaptive INT4 + FP16 KV as a conservative
low-memory candidate. Native mixed KV is an explicitly selectable,
smoke-quality-qualified memory-efficient option for 0.5B only. Packed GPTQ-style
INT4 requires the locally exported V9 checkpoint.

For 1.5B, FP32 attention must be used; the new profile limits running
concurrency to one in view of original long-C4 exact-token drift. For 3B
the selected profile uses streaming INT4, legacy attention and graph buckets to
2048, with the new 1,400-prompt-token cap for conservative four-row capacity.

## Experimental / excluded
- Combined INT4 weights + INT8 G32 KV: original-suite raw RMSE 13.81% > 12%.
- D128 native attention: inconsistent exact parity and real-serving speedups.
- Speculative decode and tensor tiled INT4 overlay: no release-default promotion.
- Guarded FlashAttention-backed prefill: available separately, not used in
  the release profile measurement. Compressed-cache unguarded path excluded.
- 1.5B original long C4 result: exact token repeat parity failed even with
  reference attention / 512 graph cap. No speed claim from that case.

## Release checklist
- [x] M9 2,539 regression tests + 36 subtests passed.
- [x] 12/12 equal-budget small-model serving trials.
- [x] Combined cache quality tested on original and holdout teacher-forced suites.
- [x] Both large-model generation preflights passed; failed repeat case flagged.
- [x] Evidence hashes, recomputed gate verifier, docs, profile tests.
- [x] M10 launcher GPU smoke on the original development machine: 7/7 distinct
  profiles passed across two runs; initial 3B startup failure recorded.
- [x] Final launcher smoke evidence preserved and independently checked.
- [ ] Review README and docs; optionally merge into main README.
- [ ] Review repository diff, commit and publish desired release tag.

The M10 host-only tests and evidence verifier are not a second CUDA regression.

## Final launcher smoke evidence

| Profile | Startup (s) | Generated tokens | Result |
|---|---:|---:|---|
| small-fp16 | 32.39 | 16 | PASS |
| small-int8 | 27.40 | 16 | PASS |
| small-int4 | 22.28 | 16 | PASS |
| small-mixed-kv | 21.29 | 16 | PASS |
| small-gptq | 23.76 | 16 | PASS |
| medium-int4 | 35.67 | 16 | PASS |
| large-int4 | 49.80 | 16 | PASS (isolated retry) |

These are startup times, not throughput figures. A one-request 16-token smoke
validates health, HTTP response, and usage/idle counters, not determinism or
long-duration reliability. The original 3B startup failure is retained in the
normalized evidence. Run `python docs/isocline_infer_v2/verify_launcher_smoke.py`.
