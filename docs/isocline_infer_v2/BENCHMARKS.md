# V2 benchmark report

> Historical validation predates the namespace migration. The evidence below is unchanged; the post-rename regression passed and all seven serving profiles passed at least once, with intermittent 3B startup failures still unresolved. See the V2 rebranding guide for the fresh validation.

## Environment and methodology

RTX 3060 Laptop GPU 6 GB; Windows; Python 3.12; PyTorch 2.15.0+cu132. M9 uses Qwen2.5-0.5B-Instruct, fixed32 HTTP/SSE workload: 128 requests per trial, concurrency 32, 0.06 s client arrival interval, 32 output-token cap. Fresh processes, two repeats with reversed profile order, startup excluded but cold graph captures included. Prefix caching enabled; graph registry coverage 88.06% of counted replay/fallback steps; 99.22% prefix request hit rate. All trials generated 4,096 tokens and passed idle ownership invariants. Medians across two trials, not confidence intervals.

| Profile | Trial 1 / 2 TPS | Median TPS | Initial allocated MiB | Peak allocated MiB | Peak reserved MiB | KV pool MiB | TTFT p50 s | Completion p50 s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FP16 | 230.15 / 223.96 | 227.06 | 1142.54 | 1334.54 | 1406.00 | 192 | 1.405 | 4.255 |
| Adaptive INT8 | 210.83 / 213.09 | 211.96 | 794.95 | 998.02 | 1518.00 | 192 | 1.533 | 4.555 |
| Adaptive INT4 | 220.47 / 220.09 | 220.28 | 644.49 | 997.73 | 1500.00 | 192 | 1.439 | 4.402 |
| INT4 + INT8 G32 KV (excluded) | 227.70 / 229.32 | 228.51 | 560.33 | 997.73 | 1305.00 | 108 | 1.371 | 4.157 |
| INT4 + mixed KV | 225.76 / 220.81 | 223.29 | 548.31 | 997.73 | 1258.00 | 96 | 1.458 | 4.247 |
| GPTQ-style INT4 | 217.00 / 201.32 | 209.16 | 644.49 | 836.49 | 880.00 | 192 | 1.505 | 4.576 |

The mixed KV profile retained 98.34% of FP16 throughput and reduced initial allocation by 52.01%; peak allocated memory declined from 1334.54 to 997.73 MiB. The raw 228.51 TPS INT4 + INT8-G32 value is *not* quality-qualified; no speedup is credited. The optional packed GPTQ-style checkpoint used 836.49 MiB peak allocated and 880 MiB peak reserved. No quality gate for combined caches implies nothing about broad model accuracy. TTFT is an HTTP first-token proxy.

## Combined weight + KV quality

Same adaptive INT4 G64 weights and FP16 KV reference; teacher-forced trajectories, three prompts × nine samples per suite. Max raw relative logit RMSE ≤12%, top-1 agreement ≥90%, top-5 inclusion ≥95%, plus finite logits/graph and cache invariants. Both original and holdout must pass.

| Cache | Suite | Max RMSE | Top-1 | Top-5 | Gate |
|---|---|---:|---:|---:|---|
| int8_g32 | original | 13.81% | 96.30% | 100.00% | FAIL |
| k8g8_v4a16 | original | 8.68% | 100.00% | 100.00% | PASS |
| int8_g32 | holdout | 6.90% | 100.00% | 100.00% | PASS |
| k8g8_v4a16 | holdout | 7.50% | 100.00% | 100.00% | PASS |

A prior M4C smoke used FP16 weights and qualified both caches; it is not a substitute for the combined INT4-weight test. Both are included in the evidence.

## Larger streaming INT4 models

Two measured waves after warmup per case, 16 output tokens/request, HTTP aggregate TPS, capture-free measured waves; FP16 KV, prefix cache disabled, 384 blocks × 16 slots. 1.5B uses FP32 attention, graph width cap 512; 3B uses legacy and graph cap 2048. Both use adaptive INT4 G64 streaming loader, with local model weights.

| Model | Case | Median TPS | TTFT p50 s | Peak allocated MiB | Repeat gate |
|---|---|---:|---:|---:|---|
| 1.5b | original_short_c1 | 45.80 | 0.164 | 1491.25 | PASS |
| 1.5b | holdout_short_c4 | 66.76 | 0.468 | 1491.25 | PASS |
| 1.5b | original_long_c1 | 3.95 | 1.793 | 1491.25 | PASS |
| 1.5b | original_long_c4 | 7.99 | 3.826 | 1491.25 | FAIL (excluded) |
| 1.5b | holdout_mixed_c4 | 10.31 | 1.469 | 1491.25 | PASS |
| 3b | short_c1 | 31.17 | 0.247 | 2532.96 | PASS |
| 3b | long_c1 | 6.01 | 2.372 | 2532.96 | PASS |
| 3b | long_c4 | 7.69 | 5.874 | 2532.96 | PASS |

The 1.5B comparisons audit exact server IDs, decoded text and usage; the 3B HTTP audit compares decoded text, usage and finish reasons, not exact server token IDs. Original long prompts are 1,155 tokens before completion. In the 1.5B original-long C4 case, request index 3 drifted at zero-based token position 3 between trials even with native D128 off: do not attribute it to the D128 kernel. This case is excluded. In the 3B run the peak reserved memory was 2,728 MiB; 1.5B peak reserved 1,726 MiB.

## Evidence

Run `python docs/isocline_infer_v2/verify_release_evidence.py` to verify hashes and recompute the central medians and gates. The M9 summary and regression JSON contain the actual trial records; only regression command paths are normalized for publication. The original uploads are represented by source SHA-256 digests, not redistributed wholesale. Raw logs remain with the owner. JUnit counted 2,575 cases including subtests; pytest console reported 2,539 tests and 36 subtests.
