# Isocline Infer V2 — release candidate

> Historical validation predates the namespace migration. The evidence below is unchanged; the post-rename regression passed and all seven serving profiles passed at least once, with intermittent 3B startup failures still unresolved. See the V2 rebranding guide for the fresh validation.

Isocline Infer is a custom single-GPU LLM inference engine written in Python, PyTorch,
C++ and CUDA. It implements the Qwen2.5 decoder, paged KV memory, continuous
batching, prefix caching, CUDA Graphs, CUDA kernels, weight quantization and
local HTTP serving. V2 extends V1 with compressed KV, streaming weight loading,
attention precision policies and bounded long-context graph execution.

**Target:** Windows 11, Python 3.12, PyTorch 2.15.0+cu132, NVIDIA GeForce RTX
3060 Laptop GPU (6 GB, SM 8.6). M9 validation was run by the repository owner on
that machine. M10 adds documentation, evidence verification, opt-in profiles and
launcher tests; it does not change existing engine defaults or tag a release.

## Results

- All seven opt-in launcher profiles passed local GPU HTTP smoke across the initial run
  and isolated retry. The first 3B startup failed; its retry completed all 16
  requested output tokens. The initial failure cause is not established.

- 2,539 regression tests and 36 subtests passed; zero failed, errored or skipped.
- 1,536 successful requests and 49,152 output tokens across 12 fresh-server
  small-model trials (128 requests, concurrency 32, 32 tokens each).
- 227.06 aggregate output tokens/s FP16 (two-trial median).
- 223.29 tokens/s INT4 weights + mixed KV, 98.34% of the FP16 rate with
  52.0% lower initial PyTorch GPU allocation and 50% smaller persistent KV pool.
- Streaming INT4 served local Qwen2.5 1.5B and 3B checkpoints. The 3B benchmark
  peaked at 2,532.96 MiB of PyTorch allocated memory.
- INT4 + INT8 G32 KV recorded 228.51 tokens/s but failed one combined numerical
  quality threshold; not a recommended combination.
- 7 of 8 selected large-model HTTP cases were repeat-qualified. The 1.5B
  original long concurrency-4 case drifted at exact token level and is excluded.

Smoke quality is not broad language-model accuracy. Aggregate TPS is not
single-request decode TPS. CUDA allocation is not total physical VRAM usage.
No cross-engine superiority is claimed.

## Start locally

Apply M10 after all preceding V2 patches, using the existing environment and
local weights. Review the selected configuration without importing CUDA:

```powershell
python run_isocline_infer_v2.py --profile small-mixed-kv --dry-run
python -u run_isocline_infer_v2.py --profile small-mixed-kv
```

The launcher binds only to 127.0.0.1, port 8000 by default, and clears inherited
Isocline Infer experiment flags in its own process before importing the engine.
It does not edit parent shell variables or model weights.

| Profile | Model | Use |
|---|---|---|
| small-fp16 | Qwen2.5-0.5B | Default launcher control |
| small-int8 | Qwen2.5-0.5B | Adaptive INT8 weights, FP16 KV |
| small-int4 | Qwen2.5-0.5B | Adaptive INT4 weights, FP16 KV |
| small-mixed-kv | Qwen2.5-0.5B | INT4 weights, native K8-G8/V4-affine-G16 KV; passed smoke gate |
| small-gptq | Qwen2.5-0.5B | Existing V9 GPTQ-style packed checkpoint |
| medium-int4 | Qwen2.5-1.5B | Streaming INT4, stable FP32 attention, serial admission |
| large-int4 | Qwen2.5-3B | Streaming INT4, legacy attention, graph limit 2048 |

The new medium profile restricts running requests to one because of the M9
long concurrent drift. Large profile caps prompt length at 1,400 tokens so
four maximum-size requests with 64 generated tokens fit the KV pool. These
are conservative launcher choices, not identical to every M9 benchmark
setting. The local GPU launcher smoke has now passed all seven profiles across
two runs; the initial 3B startup failure remains unexplained.

The API implements a subset of OpenAI-compatible chat/completions and SSE;
it has no public-service security or multi-tenant isolation guarantee.

## Release documentation

- [Architecture](docs/isocline_infer_v2/ARCHITECTURE.md)
- [Benchmarks and gates](docs/isocline_infer_v2/BENCHMARKS.md)
- [Reproduction and launch](docs/isocline_infer_v2/REPRODUCE.md)
- [Release notes](docs/isocline_infer_v2/RELEASE_NOTES.md)
- [Known limitations / possible V3 work](docs/isocline_infer_v2/LIMITATIONS.md)

Run the stand-alone verifier and launcher tests:

```powershell
python docs/isocline_infer_v2/verify_release_evidence.py
python docs/isocline_infer_v2/verify_launcher_smoke.py
python -m unittest discover -s tests -p test_v2_release_m10.py -v
python -u -m benchmarks.smoke_v2_launcher
```

No model weights or native binaries are included in the patch. Preserve
README_ISOCLINE_INFER_V1.md for historical comparison. Update the main README or
publish a repository tag only after reviewing the evidence and smoke test.
