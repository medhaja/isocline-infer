# Isocline Infer V2 M7B — bounded long-context decode graphs and real HTTP serving

> Historical milestone notes. The current repository already includes these changes. Do not reapply the old patch-installation commands; original hash-bound installers are archived under `history/v2_pre_rebrand/patches/`.

M7A1 validated the FP32 QK/softmax/value accumulation repair for Qwen2.5-1.5B.
The previous graph registry supported widths up to 512. This patch changes
only the graph classification/registry configuration; it does not change
model weights, precision arithmetic, KV pool layout, scheduler or HTTP API.

## Opt-in policy
- ISOCLINE_INFER_GRAPH_MAX_CONTEXT=512 (unchanged default), 1024, or 2048.
- ISOCLINE_INFER_LONG_GRAPH_MAX_BATCH=4 (default), or 1/2.
  Larger graph keys above width 512 fall back to eager, including padded
  batches whose bucket size exceeds this cap. Short graphs are unaffected.
- The existing context-padding ratio and registry capacity are still enforced.
  The graph registry is bounded, not a preallocated collection of all shapes.
  This patch does not introduce eviction or retry after CUDA capture failures.
- Policies are read once at executor creation. Restart the worker to change.
- Long CUDA graphs can consume more VRAM; keep this experimental on 6GB hardware.

## Benchmark
Requires M7A, M7A1, the V6 real HTTP benchmark helpers, validated adaptive
INT4 G64 profile and local unquantized Qwen2.5 1.5B and 3B checkpoints.
No new CUDA extension is built. The benchmark resets ISOCLINE_INFER_* settings
only in its child process, sets the known safe model-specific attention
precision (1.5B fp32; 3B legacy), keeps reference prefill and FP16 KV,
and loads native streaming INT4. Each fresh child binds localhost only.
It will refuse to use an occupied port. Prefix caching is disabled to isolate
context-width policy. 384 fixed FP16 blocks (6144 tokens, plus reserved graph
scratch) fit the selected four-request workload. Actual token lengths are
validated before startup. Do not run other GPU-heavy processes concurrently.

Each arm first checks real model long-context finite logits before every
argmax, rejects collapsed output and checks allocator cleanup. Both arms
must produce the same preflight tokens. The HTTP benchmark uses greedy SSE
chat completions with actual prompt/output token counts and streaming TTFT
(first visible text, not necessarily first token). It exercises short C1,
long C1, long C4; cap 16, two measured waves per case. Warmup is untimed.
Trials that capture new graphs are excluded and retried up to three extra
waves. Graph usage is measured through /metrics, along with VRAM lifetime
peaks (including startup/capture) and generated output strings.

Speedup is credited only for completed capture-free trials with identical
text, usage and finish reasons, full 16-token budgets, passing preflight
token parity and actual extended graph replays for long cases. HTTP text
parity is not proof of exact token-ID parity; preflight is exact token-ID
parity. This is a small controlled workload, not a saturation throughput
claim. Admission timing may change batch shape; inspect actual graph keys.

The benchmark preserves a separate server log, effective environment,
preflight, and results per arm under v2_m7b_runs. If an earlier failed run
left this directory, choose --output-dir v2_m7b_runs_retry rather than
overwriting evidence. Use --models 1.5b (or 3b) for a single model.

## Installation and validation
    python apply_long_graph_m7b.py --check
    python apply_long_graph_m7b.py
    python -m pytest tests/test_long_graph_m7b.py tests/test_attention_precision_m7a1.py -v
    python -u -m benchmarks.benchmark_long_graph_serving_m7b

Upload v2_m7b_tests.log, v2_m7b_benchmark.log, v2_m7b_summary.json. If
startup fails, upload the corresponding v2_m7b_runs/<model>_<cap>/server.log
too. Installer verifies the prior graph module hash; if different it stops
before edits rather than overwriting unrecognized changes.
