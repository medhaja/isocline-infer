# Reproduce and operate Isocline Infer V1

## 1. Environment and assets

Validated setup: Windows, Python 3.12.16, PyTorch 2.15.0+cu132, CUDA build 13.2, GeForce RTX 3060 Laptop GPU 6 GB / SM86. Native extension builds require the matching CUDA development toolkit, MSVC x64 C++ compiler and linker, and Ninja. Runtime dependencies used by this project include PyTorch, Transformers, Safetensors, FastAPI, Uvicorn, HTTPX and PyTest. Use the repository's actual environment/dependency specification; this release package does not install packages or change the CUDA toolchain.

Check the active environment from Isocline Infer root:

```powershell
# Activate your existing Python/CUDA development environment first.
python -c "import sys, torch; print(sys.version); print(torch.__version__, torch.version.cuda); print(torch.cuda.get_device_name(0)); print(torch.cuda.get_device_capability(0))"
Get-Command cl.exe,nvcc.exe,ninja.exe
```

If your existing project provides `setup_cuda_env.ps1`, run it to initialize the compiler paths before building extensions. The laptop build has used:

```powershell
$env:TORCH_CUDA_ARCH_LIST = "8.6"
$env:MAX_JOBS = "2"
```

The original local checkpoint is Qwen2.5-0.5B-Instruct in `models/qwen-0.5b`, as defined by `ServerConfig.model_path`. It must contain the original config, model Safetensors and tokenizer assets. Obtain model files under their original license. No model weights, compiled extension cache or environment binaries are bundled with this documentation patch. The validated native INT4 group-64 dispatch profile is `int4_dispatch_sm86_g64.json`. Other GPU architectures require their own validation and dispatch profile; do not assume the SM86 measurements transfer unchanged.

## 2. Precision setup

Choose one of these modes **before** starting the server. Restart it to change mode.

| Mode | `ISOCLINE_INFER_WEIGHT_QUANTIZATION` | Additional settings |
|---|---|---|
| Original FP16 | `fp16` | Clear checkpoint override |
| Original INT8 | `int8` | `ISOCLINE_INFER_INT8_BACKEND=adaptive` |
| Original max-abs INT4 | `int4` | Group 64, `ISOCLINE_INFER_INT4_BACKEND=adaptive`, SM86 profile |
| Startup mixed | `mixed` | `ISOCLINE_INFER_MIXED_POLICY=quality550`; both adaptive backends |
| Saved activation-weighted INT4 | `checkpoint` | `ISOCLINE_INFER_QUANTIZED_CHECKPOINT` points to `checkpoints/isocline_infer_v9/activation_weighted` |
| Saved GPTQ-style INT4 | `checkpoint` | Directory `checkpoints/isocline_infer_v9/gptq_block` |
| Saved mixed quality550 | `checkpoint` | Directory `checkpoints/isocline_infer_v9/quality550` |

Set the supported native weight backend options for INT4/INT8/mixed/checkpoint:
```powershell
$env:ISOCLINE_INFER_INT4_GROUP_SIZE = "64"
$env:ISOCLINE_INFER_INT4_DISPATCH_PROFILE = "int4_dispatch_sm86_g64.json"
$env:ISOCLINE_INFER_INT4_BACKEND = "adaptive"
$env:ISOCLINE_INFER_INT8_BACKEND = "adaptive"
```

To reproduce the historical server feature configuration manually (the benchmark runner sets these itself):

```powershell
$env:ISOCLINE_INFER_BATCHED_GRAPH = "1"
$env:ISOCLINE_INFER_PADDED_GRAPH = "1"
$env:ISOCLINE_INFER_GRAPH_GREEDY = "1"
$env:ISOCLINE_INFER_REUSE_GRAPH_METADATA = "1"
$env:ISOCLINE_INFER_MAX_CONTEXT_PADDING_RATIO = "3"
$env:ISOCLINE_INFER_MAX_DECODE_GRAPHS = "12"
$env:ISOCLINE_INFER_VECTORIZED_DECODE = "1"
$env:ISOCLINE_INFER_NATIVE_RMSNORM = "1"
$env:ISOCLINE_INFER_FUSED_RESIDUAL_RMSNORM = "1"
$env:ISOCLINE_INFER_FUSED_SWIGLU = "1"
$env:ISOCLINE_INFER_NATIVE_PAGED_ATTENTION = "0"
$env:ISOCLINE_INFER_GRAPH_PROFILE = "0"
$env:ISOCLINE_INFER_PROFILE = "0"
$env:ISOCLINE_INFER_DEBUG = "0"
```

Example for a saved INT4 checkpoint:

```powershell
$env:ISOCLINE_INFER_WEIGHT_QUANTIZATION = "checkpoint"
$env:ISOCLINE_INFER_QUANTIZED_CHECKPOINT = (Resolve-Path "checkpoints/isocline_infer_v9/activation_weighted").Path
python -u run_server.py --host 127.0.0.1 --port 8000 --threads 1 --loop selector
```

The standalone checkpoint contains copied tokenizer/config assets and packed weights, but the server may still use its configured source model path for tokenizer/config; the assets are checked for consistency. The original FP projection weight file is not needed by the packed loading route. Direct programmatic loading can use the exported directory as model path.

If you need to clear quantization overrides:

```powershell
Remove-Item Env:ISOCLINE_INFER_WEIGHT_QUANTIZATION,Env:ISOCLINE_INFER_QUANTIZED_CHECKPOINT,Env:ISOCLINE_INFER_INT4_BACKEND,Env:ISOCLINE_INFER_INT8_BACKEND,Env:ISOCLINE_INFER_MIXED_POLICY -ErrorAction SilentlyContinue
```

## 3. HTTP smoke test

In a second terminal:

```powershell
Invoke-RestMethod "http://127.0.0.1:8000/health"
Invoke-RestMethod "http://127.0.0.1:8000/v1/models"

$body = @{
    model = "qwen2.5-0.5b"
    messages = @(@{role="user"; content="What is continuous batching for LLM inference?"})
    temperature = 0
    max_tokens = 64
    stream = $false
} | ConvertTo-Json -Depth 5

Invoke-RestMethod -Uri "http://127.0.0.1:8000/v1/chat/completions" -Method Post -ContentType "application/json" -Body $body
Invoke-RestMethod "http://127.0.0.1:8000/metrics"
```

For SSE streaming, set `stream=$true` and optionally `stream_options=@{include_usage=$true}` in the request before JSON conversion. The API exposes a subset of OpenAI-compatible routes: chat completions, completions, model listing, health/metrics and request cancellation. Greedy selection is the validated benchmark path; do not assume arbitrary external API sampling arguments or full API interoperability. Use localhost; deployment behind authentication, TLS, request limits and additional production controls is outside this release.

## 4. Correctness and V8 quality

Stop any running GPU server before running these commands:

```powershell
Remove-Item Env:ISOCLINE_INFER_WEIGHT_QUANTIZATION,Env:ISOCLINE_INFER_QUANTIZED_CHECKPOINT,Env:ISOCLINE_INFER_INT4_BACKEND,Env:ISOCLINE_INFER_INT8_BACKEND,Env:ISOCLINE_INFER_MIXED_POLICY -ErrorAction SilentlyContinue

python -m pytest tests -q
python -u -m benchmarks.check_gptq_int4
```

V1 observed 1,775 passed plus 24 subtests. V8 compares six precision/quantizer variants, calibrates 32 handwritten prompts, evaluates 20 separate prompts, and checks reference/native GPTQ parity. It may take several minutes. A test count can change if code changes; do not rely on a count alone.

## 5. Export and check saved checkpoints (V9)

Run only if the default checkpoint directories do not already exist. The runner refuses to overwrite them.

```powershell
python -u -m benchmarks.check_quantized_checkpoint
```

To create a separate repeat:

```powershell
python -u -m benchmarks.check_quantized_checkpoint --output-root checkpoints/isocline_infer_v9_repeat
```

Checkpoints contain the custom packed Safetensors format, manifest, and model assets. Full original FP16 projection tensors and calibration Hessians are not persisted. Default exports: `activation_weighted`, `gptq_block`, `quality550`. Export supports the optional `maxabs_int4` variant. Allow at least 2 GB free disk space; actual tokenizer/config overhead is additional to weight-file sizes. Do not include copyrighted/model weight files in public Git unless the relevant license permits.

## 6. Release serving benchmark (V10)

Expected `isocline_infer/server/config.py` settings from the validated run:

| Field | Value |
|---|---|
| model_name | qwen2.5-0.5b |
| num_blocks | 1024 |
| block_size | 16 |
| max_running_requests | 32 |
| max_batched_tokens | 256 |
| prefill_chunk_size | 128 |
| max_pending_requests | 64 |
| max_stream_buffer | 64 |
| max_prompt_tokens | 4096 |
| max_output_tokens | 1024 |
| request_timeout_seconds | 180.0 or higher (180.0 in V10) |
| enable_prefix_cache | True |

Stop any existing server first. Use a fresh output directory, retain original logs, and ensure no competing GPU workload. The runner validates these settings rather than editing local configuration.

```powershell
python -u -m benchmarks.benchmark_release_serving --repeats 1 --output-dir release_serving_v10_repeat
```

For a repeat study of equal-output conditions (use a fresh output name):

```powershell
python -u -m benchmarks.benchmark_release_serving --workloads fixed32 --repeats 3 --output-dir release_serving_fixed32_repeats
```

For a single precision:

```powershell
python -u -m benchmarks.benchmark_release_serving --modes activation_weighted --workloads fixed32 --output-dir release_serving_activation_weighted
```

The runner writes CSV/JSON, server logs, per-request fixed-cap records and ZIP archive. Do not compare separate thread counts, graph settings or output budgets as like-for-like. First-token latency means first nonempty streamed text, not a CUDA timestamp. Read [BENCHMARKS.md](BENCHMARKS.md) for caveats.

## 7. Verify this release evidence

From Isocline Infer root:

```powershell
python docs/isocline_infer_v1/verify_release_evidence.py
```

If all six original uploaded evidence files are in the current directory, optionally verify original source SHA-256 too:

```powershell
python docs/isocline_infer_v1/verify_release_evidence.py --source-dir .
```

The script uses the Python standard library. It detects inconsistent packaged records and mismatched checksums. It does not rerun tests, exercise the GPU, independently authenticate logs or prove the repository commit that produced them.
