# Isocline Infer

**A custom single-GPU LLM inference engine built in Python, PyTorch, C++ and CUDA.**

Isocline Infer is an independent inference-engineering project focused on the components that determine serving latency, throughput and GPU memory efficiency. It implements the Qwen2.5 decoder and its own scheduling, KV memory management, CUDA graphs and native quantized execution paths.

## V2 results

Measured on an NVIDIA GeForce RTX 3060 Laptop GPU (6 GB), Windows 11, Python 3.12 and PyTorch 2.15.0+cu132.

| Metric | Measured result |
|---|---:|
| V2 pre-rebrand regression tests | 2,539 passed + 36 passing subtests |
| Fixed-budget HTTP requests | 1,536 successful |
| FP16 aggregate throughput | 227.06 tokens/s |
| Adaptive INT4 + mixed KV throughput | 223.29 tokens/s |
| INT4 + mixed KV initial GPU allocation | 548.31 MiB |
| Largest model served | Qwen2.5-3B-Instruct, streaming INT4 |
| Serving profiles smoke-tested | 7/7 distinct profiles passed across two runs |

Throughput is the median of two fresh-server trials per precision profile on Qwen2.5-0.5B-Instruct, 128 requests, concurrency 32, 32 generated tokens per request. Mixed KV retained 98.34% of FP16 throughput with approximately 52% lower initial PyTorch GPU allocation and a 50% smaller persistent KV pool. These are aggregate serving measurements, not single-request decode rates or comparisons against other engines. Allocation is PyTorch-tracked memory, not total physical VRAM usage.

The initial 3B launcher startup failed, then the isolated retry passed; the cause of that failure remains unknown. One 1.5B long-context concurrency-4 case failed exact-token repeat parity. The INT4-weight + INT8-G32-KV combination exceeded its quality-error threshold and is not a recommended release profile. See the [benchmark report](docs/isocline_infer_v2/BENCHMARKS.md) for results, methodology and exclusions.

## Engine capabilities

- Continuous batching, chunked prefill and request preemption.
- PagedAttention, block allocation, prefix reuse, reference counting and copy-on-write.
- Batched and padded CUDA Graph decode with greedy replay and bounded context buckets.
- Native CUDA RMSNorm, fused residual RMSNorm, SwiGLU and paged attention.
- Adaptive INT8 and INT4 weight-only quantization with GEMV, GEMM and split-K dispatch.
- Activation-weighted calibration, block-diagonal GPTQ-style quantization and packed checkpoint reload.
- Native grouped INT8 KV and selected mixed INT4 KV representation; streaming INT4 model loading.
- Numerical attention policies and guarded PyTorch SDPA-backed prefill.
- Local OpenAI-compatible subset of chat/completions, SSE streaming, usage reporting, health and metrics.

Experimental tensor-core INT4 dispatch, speculative decoding and native D128 attention are implemented but not promoted into the recommended release profiles.

## Start locally

```powershell
git clone https://github.com/medhaja/isocline-infer.git
cd isocline-infer
```

Prepare the environment, native CUDA build prerequisites and local Qwen2.5 weights described in the [reproduction guide](docs/isocline_infer_v2/REPRODUCE.md). Model weights are not included. In the existing validated environment:

```powershell
# Activate your existing Python/CUDA development environment first.
python run_isocline_infer_v2.py --profile small-mixed-kv --dry-run
python -u run_isocline_infer_v2.py --profile small-mixed-kv
```

The launcher binds to loopback on port 8000 by default. The medium (1.5B) profile uses FP32 attention with serial admission; the large (3B) profile uses streaming INT4 and a conservative prompt cap. The API is intended for local serving and is not validated for public multi-tenant production use.

## Reproduce the evidence

```powershell
python docs/isocline_infer_v2/verify_release_evidence.py
python docs/isocline_infer_v2/verify_launcher_smoke.py
python -m unittest discover -s tests -p test_v2_release_m10.py -v
```

These verify historical measurement records and test launcher configuration. Full regression and GPU smoke require the supported hardware, toolchain and model assets.

## Detailed documentation

- [Architecture](docs/isocline_infer_v2/ARCHITECTURE.md)
- [Benchmark report and quality gates](docs/isocline_infer_v2/BENCHMARKS.md)
- [Reproducibility and launch profiles](docs/isocline_infer_v2/REPRODUCE.md)
- [V2 release notes](docs/isocline_infer_v2/RELEASE_NOTES.md)
- [Limitations and future research](docs/isocline_infer_v2/LIMITATIONS.md)
- [Historical Isocline Infer V2 documentation](README_ISOCLINE_INFER_V2.md)
- [Historical Isocline Infer V1 documentation](README_ISOCLINE_INFER_V1.md)

## Naming and compatibility

The repository is `isocline-infer`, its Python namespace is `isocline_infer`, the launcher is `run_isocline_infer_v2.py` and runtime flags use `ISOCLINE_INFER_*`. The pre-rebrand V2 throughput and memory measurements above remain historical. On December 19, 2026, the renamed runtime passed 2,557 regression tests and 43 subtests on the original RTX 3060 Laptop GPU. All seven serving profiles passed at least once; the 3B INT4 profile exited twice at startup and passed an isolated diagnostic run (50.23 s startup, 16 output tokens). Its intermittent startup failure remains unresolved. No fresh throughput or memory benchmark was run as part of the rename.

Existing packed V9 assets remain readable without conversion. New exports use branded filenames and format identifiers. See the [migration guide](docs/isocline_infer_v2/REBRANDING.md).
