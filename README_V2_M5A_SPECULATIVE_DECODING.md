# Isocline Infer V2-M5A — greedy prompt-lookup speculative decoding

> Historical milestone notes. The current repository already includes these changes. Do not reapply the old patch-installation commands; original hash-bound installers are archived under `history/v2_pre_rebrand/patches/`.

M4C finalized mixed K8-G8 / V4-affine-G16 KV. This additive patch introduces
real target-model speculative verification without extra weights. It is an
experimental offline runner, not a new HTTP serving route.

## Algorithm and invariants

1. Prefill via the normal packed batch executor and emit the first greedy
   token. Leave that token pending (not yet cached).
2. Search the last 4096 known prompt/output tokens for the longest matching
   suffix (2–5 grams); copy up to 4 known continuation tokens by default.
3. Execute one target forward per packed batch on pending plus proposed draft
   tokens. Select all hidden positions through PackedBatch.last_indices;
   project and argmax on the target.
4. Emit only a verified matching prefix, then a target correction or bonus.
   On stop/length limits, truncate immediately.
5. Retain KV for pending plus emitted tokens except the final one; release
   discarded full pages after execute_batch synchronizes. Stale partial-page
   bytes are outside logical length and overwritten on future append.
6. If no matching n-gram, perform ordinary single-token target decode.

No speculative suffix is published to prefix cache. The scheduler, normal
executor, default KV configuration and sampling paths are unmodified.
The adapter reuses existing preflight allocation, COW and graph classification.
Multi-token verification falls back to eager packed causal attention, so
speedup is NOT guaranteed against optimized one-token CUDA Graphs.
Speculation is greedy only. Finite-precision kernel/shape differences can
change argmax; exact token parity is tested.

## Run (PowerShell from Isocline Infer root)

    python -m pytest tests/test_speculative_core_m5a.py tests/test_speculative_gpu_m5a.py -v
    python -u -m benchmarks.benchmark_speculative_m5a

Tests cover mock target correctness, n-gram lookup, full/partial acceptance,
first rejection, stop/budget, randomized ragged batches, real allocator
invariants, shared references, GPU target multi-position verification,
reallocation, graph fallback, and native mixed KV COW. CPU tests use actual
Isocline Infer SequenceState and BlockAllocator.

Benchmark uses local Qwen2.5-0.5B FP16 weights and identical request sets per
paired trial. Compares FP16 and accelerated mixed K8/V4 KV separately at batch
sizes 1 and 4, on copy-like and natural workloads, two timed repeats,
alternating order after warmup. No extra model downloads. Logs exact token
IDs, stop reasons, accepted/proposed tokens, rollback counts, target calls,
graph replay/capture, peak memory, wall time and offline end-to-end TPS.
No speedup claim if outputs differ. Both methods share the single-token
graph route when possible. This is offline, not HTTP serving.

For a quick run use --kv fp16 --batch-sizes 1 --repeats 1 --max-tokens 16.
Do not compare absolute TPS to earlier HTTP fixed32 measurements.
Next: optimize verification based on acceptance and target call reduction.

Validation in patch-generation environment: all nine CPU core unit tests
passed, including 40 randomized batches. Python syntax and archive integrity
checked. Real PyTorch/CUDA tests require the user's GPU environment.
