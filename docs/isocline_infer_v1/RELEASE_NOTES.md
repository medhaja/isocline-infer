# Isocline Infer V1.0.0 release candidate

**Target validation completed:** December 18, 2026 (IST).  
**Repository publication:** not performed by this documentation patch.

## What is included in the technical milestone

- Qwen2.5-style decoder and pretrained load/inference.
- Prefill/incremental decode; static and paged cache execution.
- Continuous batching, chunked prefill, scheduling, preemption and prefix reuse.
- CUDA Graph registry with padded batch execution, metadata reuse and greedy GPU sampling.
- Native CUDA RMSNorm, residual RMSNorm, SwiGLU and paged attention.
- Packed symmetric INT8 reference and adaptive kernel dispatch, including GEMV/GEMM/Split-K.
- Packed signed group-64 INT4 reference and native GEMV/GEMM/Split-K/adaptive routes.
- Activation-weighted scale search; block-diagonal GPTQ-style compensation.
- Mixed precision policy experiment; quality550 uses 96 INT4 and 72 INT8 projections across 24 layers.
- Custom packed Safetensors checkpoint format: exact reload, native backend activation and tokenizer/config assets.
- Local HTTP serving with SSE, usage counts, request lifecycle, health and metrics.

## Validation summary

- V8: 27 tests passed; all 168 projections calibrated. Native/reference GPTQ top-1 agreement 263/263 holdout positions.
- V9: 26 tests passed; three real checkpoint roundtrips; 459 exact state tensors per reload and identical reference logits.
- V10: 1,775 full regression tests plus 24 subtests passed in 141.08s.
- 12/12 HTTP serving runs completed; 1,152/1,152 requests successful and all idle ownership invariants passed.
- Matched fixed32 workload: 212.01 FP16 tok/s, 206.82 INT4 adaptive tok/s, and 201.29 activation-weighted INT4 tok/s at concurrency 32.
- Direct GPTQ-style checkpoint weight file 451.79 MiB; 3.23-second adaptive load in the V9 run. Model-only loading peak 452.12 MiB (not full server memory).

These are aggregate output throughput and memory measurements, not per-stream speed or universal claims. [Detailed results](BENCHMARKS.md) and evidence are provided.

## Release checklist

Completed in the user-run validation:

- [x] Native INT4 correctness and adaptive dispatch
- [x] Model integration and quantization quality smoke tests
- [x] Packed checkpoint export/load, integrity and parity
- [x] Full CUDA/CPU regression
- [x] Historical and fixed-cap end-to-end HTTP benchmarks
- [x] Idle page/cache ownership and graph replay checks
- [x] Evidence consistency and original upload hash cross-check

Repository-owner actions still required:

- [ ] Apply/review this V11 additive documentation package.
- [ ] Review actual working tree and verify all earlier implementation patches are in the intended source commit.
- [ ] Confirm project license, original model license and external dependencies; do not publish local weights, tokens/secrets, CUDA build cache or unrelated files.
- [ ] Commit chosen code and documentation (review staged diff). The release patch does not overwrite an existing README.
- [ ] Create and publish a version tag/release on the reviewed source commit. Suggested tag: `v1.0.0` if unused.
- [ ] If desired, repeat the benchmark to estimate variance and attach sanitized benchmark evidence to the release.

Suggested final release description:

> Isocline Infer v1.0.0 is a single-GPU PyTorch/CUDA LLM inference engine with continuous batching, paged KV memory, prefix caching, CUDA Graphs, native operators, native INT8/INT4 adaptive dispatch and packed quantized checkpoint loading. Validated on a 6 GB RTX 3060 Laptop GPU with Qwen2.5-0.5B-Instruct: 1,775 passing tests (+24 subtests), 1,152 successful HTTP requests, and 206.82 aggregate INT4 output tok/s versus 212.01 FP16 tok/s under one matched 4,096-token workload.

The scope is a research/engineering release. See [ROADMAP.md](ROADMAP.md) for unsupported or future capabilities.
