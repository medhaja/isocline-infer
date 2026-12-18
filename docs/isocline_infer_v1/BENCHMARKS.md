# Isocline Infer V1 performance and correctness report

> Historical validation predates the namespace migration. The evidence below is unchanged; the post-rename regression passed and all seven serving profiles passed at least once, with intermittent 3B startup failures still unresolved. See the V2 rebranding guide for the fresh validation.

Validation recorded December 18, 2026 (IST). Results are from the user's uploaded target-laptop logs, not a benchmark reproduced on the documentation host. The original evidence file SHA-256 digests and normalized machine-readable records are retained in [evidence](evidence/release_evidence.json).

## Test environment

| Item | Configuration |
|---|---|
| GPU | NVIDIA GeForce RTX 3060 Laptop GPU (6 GB, SM86) |
| Platform | Windows (win32) |
| Python | 3.12.16 |
| PyTorch | 2.15.0+cu132 |
| CUDA build | 13.2 |
| Model | Qwen2.5-0.5B-Instruct |
| Inference threads | 1 intra-op / 1 inter-op |
| Server | 127.0.0.1, fresh Uvicorn process per run, selector event loop |
| Scheduler | 32 running requests, 256 batched tokens, 128-token prefill chunks |
| KV pages | 1,024 × 16 token slots; prefix cache enabled |
| Graph configuration | batched/padded, registry capacity 12, context padding ratio 3, metadata reuse and greedy graph path |
| Native operator flags | RMSNorm, residual RMSNorm and SwiGLU enabled; native paged attention disabled for comparative benchmark |

## Regression and serving validation

- **1,775 tests passed and 24 subtests passed in 141.08 seconds.** No failures or skips reported.
- 12/12 live HTTP benchmark workloads; 1,152/1,152 requests succeeded; 61,775 output tokens generated.
- All runs satisfied idle KV and prefix ownership invariants, native startup confirmation (where selected) and greedy CUDA Graph execution.
- One trial per combination; cold graph creation and request scheduling overhead are included. Run more repetitions to estimate uncertainty.

## Fixed 32-token-cap comparison (primary)

128 requests per mode, 32 concurrent clients, .06-second stagger, greedy sampling, same prompts and **4,096 actual output tokens per mode**. All 768 individual requests reached their cap and finished with length. This controls output length without modifying EOS behavior; text and quality may still differ.

| Precision | Output tok/s | TTFT p50 / p95 (s) | Completion p50 / p95 (s) | Initial / peak CUDA allocation (MiB) | Startup to healthy (s) |
|---|---:|---:|---:|---:|---:|
| FP16 | 212.01 | 1.585 / 1.877 | 4.596 / 4.994 | 1142.54 / 1334.54 | 21.75 |
| INT8 adaptive | 204.47 | 1.570 / 1.975 | 4.733 / 5.230 | 794.95 / 998.02 | 20.75 |
| INT4 adaptive (max-abs) | 206.82 | 1.597 / 1.905 | 4.674 / 5.132 | 644.49 / 997.73 | 20.83 |
| Activation-weighted INT4 (packed) | 201.29 | 1.631 / 1.968 | 4.770 / 5.433 | 644.49 / 836.49 | 23.40 |
| GPTQ-style INT4 (packed) | 179.56 | 1.968 / 2.446 | 5.474 / 5.823 | 644.49 / 836.49 | 25.45 |
| Quality550 mixed (packed) | 172.69 | 2.038 / 2.577 | 5.614 / 6.406 | 740.42 / 932.42 | 25.36 |

All six runs had 88.06% graph coverage (replays / (replays + fallbacks), not percentage of tokens). Adaptive max-abs INT4 delivered 97.6% of FP16 throughput and 43.6% lower initial allocation. The saved activation-weighted checkpoint delivered 94.9% of FP16 throughput, with 37.3% lower peak allocation. INT8 retained the best measured quantized-model agreement with FP16; activation-weighted INT4 is a candidate for a balanced memory/quality/throughput configuration.

## Historical comparison (secondary)

64 requests per mode, concurrency 32, .12-second stagger, seed 42, max lengths sampled from 32, 64, 128 or 256; 6,400 requested output tokens per mode. Only three modes generated their full token budget. Report actual output and avoid declaring equal-workload speedups for the short-output rows.

| Precision | Actual output tokens | Aggregate tok/s | TTFT p50 / p95 (s) | Graph coverage | Initial / peak CUDA allocation (MiB) |
|---|---:|---:|---:|---:|---:|
| FP16 | 6,400/6,400 | 188.55 | 1.376 / 1.955 | 94.57% | 1142.54 / 1334.54 |
| INT8 adaptive | 6,400/6,400 | 170.21 | 1.040 / 1.911 | 93.02% | 794.95 / 998.02 |
| INT4 adaptive (max-abs) | 6,354/6,400 | 169.11 | 1.046 / 1.997 | 92.76% | 644.49 / 997.73 |
| Activation-weighted INT4 (packed) | 6,400/6,400 | 165.72 | 1.248 / 1.825 | 92.51% | 644.49 / 836.49 |
| GPTQ-style INT4 (packed) | 6,394/6,400 | 168.36 | 1.211 / 2.566 | 93.18% | 644.49 / 836.49 |
| Quality550 mixed (packed) | 5,251/6,400 | 156.21 | 1.109 / 1.730 | 93.13% | 740.42 / 932.42 |

## Quantization fidelity (V8)

32 handcrafted calibration prompts (438 tokens), 20 separate handwritten holdout prompts (263 positions, 243 teacher-forced next-token targets). Metrics are FP16-relative KL divergence across positions, mean logit cosine and teacher-forced NLL on this small held-out sample. They are **not** external standardized task-accuracy or perplexity benchmarks.

| Variant | KL ↓ | NLL ↓ | Mean cosine ↑ | Last-token top-1 matches / 20 | Model-only GPU allocation (MiB) |
|---|---:|---:|---:|---:|---:|
| FP16 | 0.0000 | 3.4241 | 0.99999 | 20/20 | 950.17 |
| INT8 | 0.0298 | 3.4439 | 0.99558 | 20/20 | 602.58 |
| INT4 max-abs | 0.6810 | 3.6549 | 0.91892 | 16/20 | 452.12 |
| INT4 activation-weighted | 0.4784 | 3.5194 | 0.92537 | 14/20 | 452.12 |
| INT4 GPTQ-style | 0.4694 | 3.5278 | 0.92748 | 15/20 | 452.12 |
| Mixed quality550 | 0.1920 | 3.5335 | 0.96638 | 19/20 | 548.05 |

Block-diagonal GPTQ-style INT4 lowers KL by 31.1% versus max-abs, and by about 1.9% versus activation-weighted; the latter has marginally lower NLL than GPTQ-style on this sample. GPTQ-style compensation improved the measured normalized local block objective by 17.4%, and 263/263 reference/native top-1 predictions matched. No full-GPTQ or full-AWQ algorithm equivalence is claimed.

## Packed checkpoint roundtrips (V9)

| Checkpoint | Weight-file size (MiB) | Direct reference load (s) | Direct adaptive load (s) | Adaptive load peak (MiB) | Native reference top-1 positions |
|---|---:|---:|---:|---:|---:|
| Activation-weighted INT4 (packed) | 451.79 | 3.11 | 5.20 | 452.12 | 261/263 |
| GPTQ-style INT4 (packed) | 451.79 | 2.79 | 3.23 | 452.12 | 263/263 |
| Quality550 mixed (packed) | 547.72 | 3.34 | 4.00 | 548.05 | 261/263 |

All three reloaded exactly 459 state tensors (458 persisted; tied weight restored) and produced bit-identical reference logits. Adaptive native comparisons met relative RMSE ≤0.02 and minimum cosine ≥0.999. Native loader timing includes validation and dispatch initialization; full HTTP startup includes additional process and runtime setup, so the two measurements are not interchangeable. In the V9 experiment some CUDA extensions may already have been loaded.

## Interpretation and limitations

- Output TPS is aggregate serving throughput, not per-request decode speed, not generated words/sec, and not a third-party comparison.
- TTFT is a first non-empty SSE text proxy; includes request handling and scheduling, not just kernel time. PyTorch allocated MiB is not external board-wide VRAM. Model-only allocations in V8/V9 differ from serving allocations in V10.
- Quantization should not necessarily increase throughput: small-model batching, dequantization/kernel efficiency, graph overhead and workload distribution all matter. Different quantized values can generate different token sequences even at equal lengths.
- Model fidelity findings are sample-specific; more held-out evaluation plus repeated serving trials are needed. No statistical confidence interval or cross-framework speedup is asserted.
- Native paged attention was deliberately disabled in V10 comparison; a future controlled study can test its effect.

## Evidence files

- [Release metadata and source hashes](evidence/release_evidence.json)
- [All 12 serving runs (CSV)](evidence/serving_results.csv) and [JSON](evidence/serving_results.json)
- [Per-mode summary](evidence/serving_summary.json)
- [768 fixed-cap request records and final ownership counters](evidence/fixed32_requests.json)
- [V8 quality records](evidence/quality_results.json)
- [V9 checkpoint roundtrip records](evidence/checkpoint_roundtrips.json)

Run `python docs/isocline_infer_v1/verify_release_evidence.py` from the Isocline Infer root to validate file integrity and cross-check these records. This checks saved evidence; it is not a substitute for a CUDA rerun.
