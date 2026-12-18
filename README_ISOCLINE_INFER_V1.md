# Isocline Infer

> Historical validation predates the namespace migration. The evidence below is unchanged; the post-rename regression passed and all seven serving profiles passed at least once, with intermittent 3B startup failures still unresolved. See the V2 rebranding guide for the fresh validation.

A custom PyTorch/CUDA LLM inference engine built and validated on a **6 GB NVIDIA RTX 3060 Laptop GPU**. Isocline Infer implements a Qwen decoder, paged KV memory and continuous batching, CUDA Graph execution, native CUDA kernels and weight-only quantization. It is a systems engineering project, not a wrapper around another inference server.

**V1 milestone:** technical validation complete; this release document is intended for the v1.0.0 release candidate. The repository owner retains control over the actual commit, tag and publication.

## Highlights

- **1,775 passing regression tests**, plus 24 passing subtests.
- **212.01 aggregate output tokens/s** in a fixed-cap FP16 HTTP serving workload with 32 concurrent clients.
- **206.82 aggregate output tokens/s** using adaptive INT4 on the same workload — 97.6% of FP16 throughput with 43.6% lower initial serving GPU allocation.
- **1,152/1,152 successful HTTP requests** and 61,775 generated output tokens across 12 fresh-server runs.
- Packed INT4 activation-weighted, block-diagonal GPTQ-style, and mixed INT8/INT4 checkpoints, verified by exact state-tensor roundtrips and native-kernel parity.

These are single-trial measurements on the specified laptop and Qwen2.5-0.5B-Instruct model; they do not establish performance on different hardware or against third-party inference engines.

## Features

| Component | Implementation |
|---|---|
| Model execution | Qwen-style decoder, RMSNorm, RoPE, GQA, SwiGLU, prefill and autoregressive decode |
| Scheduling | Continuous batching, chunked prefill, request admission, cancellation and preemption |
| KV memory | Paged KV cache, block allocation, prefix caching, reference counting, copy-on-write and eviction |
| CUDA Graphs | Batched/padded decode, graph registry, reusable metadata, greedy GPU sampling |
| Native operations | CUDA RMSNorm, residual RMSNorm, SwiGLU, paged attention; native INT8 and INT4 dispatch |
| Quantization | Symmetric per-channel INT8, groupwise INT4, activation-weighted scale optimization, GPTQ-style block compensation, mixed precision |
| Persistence | Isocline Infer-specific packed Safetensors with config/tokenizer assets, SHA-256 validation and direct reload |
| Serving | Local FastAPI HTTP server, chat/completion requests, SSE streaming, usage reporting, health and metrics |

## Validated performance

128 requests, 32 concurrent clients, 32 generated output tokens per request, 4,096 output tokens per configuration. Fresh process for each mode, batched/padded CUDA Graphs and prefix caching enabled.

| Mode | Aggregate output tok/s | Initial CUDA allocation | Peak CUDA allocation |
|---|---:|---:|---:|
| FP16 | 212.01 | 1,142.54 MiB | 1,334.54 MiB |
| Adaptive INT8 | 204.47 | 794.95 MiB | 998.02 MiB |
| Adaptive INT4 | 206.82 | 644.49 MiB | 997.73 MiB |
| Activation-weighted INT4 | 201.29 | 644.49 MiB | 836.49 MiB |
| GPTQ-style INT4 | 179.56 | 644.49 MiB | 836.49 MiB |
| Mixed quality550 | 172.69 | 740.42 MiB | 932.42 MiB |

All six reached the full token budget. CUDA allocation is PyTorch-tracked memory, not total physical VRAM usage. Initial serving allocation includes model/cache/runtime setup; peak includes the workload. Native paged attention is implemented but intentionally disabled in these release comparisons to match earlier benchmark settings.

[Complete benchmark methodology, quality, startup times and evidence](docs/isocline_infer_v1/BENCHMARKS.md).

## Quick start (validated Windows environment)

Use the existing Isocline Infer Python environment and local Qwen checkpoint under `models/qwen-0.5b` (see [reproduction guide](docs/isocline_infer_v1/REPRODUCE.md)). Start a local FP16 server:

```powershell
Remove-Item Env:ISOCLINE_INFER_QUANTIZED_CHECKPOINT -ErrorAction SilentlyContinue
$env:ISOCLINE_INFER_WEIGHT_QUANTIZATION = "fp16"
python -u run_server.py --host 127.0.0.1 --port 8000 --threads 1 --loop selector
```

In another terminal:

```powershell
$body = @{
    model = "qwen2.5-0.5b"
    messages = @(@{role="user"; content="Explain GPU parallelism in simple terms."})
    temperature = 0
    max_tokens = 64
    stream = $false
} | ConvertTo-Json -Depth 5

Invoke-RestMethod -Uri "http://127.0.0.1:8000/v1/chat/completions" -Method Post -ContentType "application/json" -Body $body
```

For saved activation-weighted INT4:

```powershell
$env:ISOCLINE_INFER_WEIGHT_QUANTIZATION = "checkpoint"
$env:ISOCLINE_INFER_QUANTIZED_CHECKPOINT = (Resolve-Path "checkpoints/isocline_infer_v9/activation_weighted").Path
$env:ISOCLINE_INFER_INT4_GROUP_SIZE = "64"
$env:ISOCLINE_INFER_INT4_DISPATCH_PROFILE = "int4_dispatch_sm86_g64.json"
$env:ISOCLINE_INFER_INT4_BACKEND = "adaptive"
$env:ISOCLINE_INFER_INT8_BACKEND = "adaptive"
python -u run_server.py --host 127.0.0.1 --port 8000 --threads 1 --loop selector
```

Stop the server before changing precision. The checkpoint must have been exported with the V9 tool; unexported model weights are not included in this repository documentation package. The API implements a compatible subset of chat/completion semantics, not every OpenAI API feature.

## Architecture and validation

- [Architecture and request/data flow](docs/isocline_infer_v1/ARCHITECTURE.md)
- [Benchmark and quantization report](docs/isocline_infer_v1/BENCHMARKS.md)
- [Reproduction and operating guide](docs/isocline_infer_v1/REPRODUCE.md)
- [V1 release notes and checklist](docs/isocline_infer_v1/RELEASE_NOTES.md)
- [Limitations and V2 roadmap](docs/isocline_infer_v1/ROADMAP.md)

Re-run tests on the supported development machine:

```powershell
python -m pytest tests -q
```

Verify the packaged evidence (no GPU needed):

```powershell
python docs/isocline_infer_v1/verify_release_evidence.py
```

## Scope

Isocline Infer V1 is a validated single-GPU research/engineering release. Multi-GPU execution, broadly validated model families, production security, comprehensive language-model evaluation, full GPTQ and standardized GPTQ/AWQ checkpoint interchange are not claimed. Speculative decoding, quantized KV cache and Tensor Core-optimized INT4 kernels are future work. See the repository's existing licensing terms and original model license before distribution; do not publish local checkpoint weights unless permitted.
