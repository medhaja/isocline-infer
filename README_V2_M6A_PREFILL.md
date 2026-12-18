# Isocline Infer V2 M6A: fused / memory-bounded packed prefill

> Historical milestone notes. The current repository already includes these changes. Do not reapply the old patch-installation commands; original hash-bound installers are archived under `history/v2_pre_rebrand/patches/`.

## What changed

- Only the packed segmented multi-token attention call is changed.
- Default: original grouped attention. Single-token decode (including native
  paged attention, compressed KV decode, and CUDA Graphs) is unchanged.
- Opt-in ISOCLINE_INFER_PREFILL_ATTENTION=auto: try forced PyTorch Flash SDPA for
  square initial prompts, then efficient SDPA or cuDNN. Rectangular chunks use
  an explicit lower-right mask for efficient/cuDNN, not upper-left is_causal.
  The math SDPA backend is not eligible. Report the successfully forced
  backend; unsupported shapes are cached with bounded capacity.
- If no fused backend supports the shape, fall back to query tiling (128
  rows per tile, reference grouped attention against the correct KV prefix).
  This bounds per-head score/softmax memory without claiming a fused kernel.
- ISOCLINE_INFER_PREFILL_ATTENTION=tiled forces the tiled reference.
  ISOCLINE_INFER_PREFILL_ATTENTION=reference (or unset) is the prior behavior.
- Flash GQA uses compact KV. Efficient/cuDNN attempts temporarily replicate
  KV for compatibility. Paged cache storage and gather/write semantics are
  unchanged. Chunked compressed KV uses the same gathered/dequantized
  tensors as the old path.
- The backend probes are intended for Isocline Infer's serial inference worker,
  not concurrent arbitrary PyTorch SDPA calls or training. Keep speculative
  M5A/M5B disabled during M6 experiments.

This is an SDPA-backed prefill milestone, not a new custom CUDA
FlashAttention kernel. Backend availability on the Windows PyTorch build
must be measured. No build/recompile is needed.

## Install and validate

Run from repository root after extracting the archive.

    python apply_prefill_m6a.py --check
    python apply_prefill_m6a.py
    python -m pytest tests/test_prefill_attention_m6a.py -v
    python -u -m benchmarks.benchmark_prefill_m6a

Installer is source-hash guarded and idempotent, with an original-source
backup. If it rejects attention.py, don't force the edit: share the
current source for reconciliation.

The benchmark measures warmed attention microbenchmarks (through 4096
tokens, initial and cached-history shapes) plus actual Qwen 0.5B packed
prefill using FP16 and mixed KV (full 512/1024/2048, chunked 2048/4096).
It checks relative output RMSE on synthetic tensors; real model checkpoints
must meet <=2% relative logit RMSE, exact checkpoint argmax, and >=95%
mean top-5 overlap for a credited speedup. This is executor prefill (not
HTTP TTFT or decode TPS). Memory is peak additional PyTorch allocated
memory above each invocation's starting allocation, not total GPU usage.
The raw reports record wall-time samples, backend usage, and failed
warmup backend probes. Fused and fallback paths are separately identified.
Default runs use three timed iterations and can take several minutes.

On completion send tests.log, benchmark.log and v2_m6a_summary.json.
