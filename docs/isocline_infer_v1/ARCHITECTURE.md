# Isocline Infer V1 architecture

Isocline Infer is a PyTorch-based inference runtime with purpose-built C++/CUDA extensions. At V1 the directly validated model is Qwen2.5-0.5B-Instruct (24 decoder layers, hidden width 896, MLP intermediate width 4864). The diagrams are logical views of the running system rather than GPU execution timelines.

## Request path

```mermaid
flowchart TD
    Client["HTTP client"] --> API["FastAPI: validate request, tokenize"]
    API --> Worker["Inference worker: queue and GPU ownership"]
    Worker --> Scheduler["Continuous batching scheduler"]
    Scheduler --> Prefill["Chunked prefill"]
    Scheduler --> Decode["Batched incremental decode"]
    Scheduler <--> KV["Paged KV cache and block allocator"]
    KV <--> Prefix["Prefix cache: reuse, eviction, copy-on-write"]
    Prefill --> Execute["Model / batch executor"]
    Decode --> Choose{"Eligible CUDA Graph?"}
    Choose -->|yes| Graph["Graph registry: capture / replay"]
    Choose -->|no| Execute
    Graph --> Model["Qwen decoder"]
    Execute --> Model
    Model <--> KV
    Model --> Sample["Token sampling / stop condition"]
    Sample --> Scheduler
    Sample --> Worker
    Worker --> SSE["Response / SSE stream and usage"]
    SSE --> Client
```

The API translates requests to token sequences, admission and cancellation handles. The inference worker owns the scheduler and GPU execution, avoiding independent concurrent callers mutating model/cache state. The scheduler batches runnable requests, chunks prefills, advances decode one token at a time, and tracks completion/preemption. SSE responses stream decoded text and, if requested, usage accounting. A greedy graph path can include sampling; graph-ineligible work can execute outside the graph.

## KV memory organization

```mermaid
flowchart LR
    A["Request A: logical blocks"] --> P1["Physical page 1"]
    A --> P2["Physical page 2"]
    B["Request B: logical blocks"] --> P1
    B --> P2
    A --> P3["Private page A"]
    B --> P4["Private page B"]
    Prefix["Cached prefix entry"] --> P1
    Prefix --> P2
    Alloc["Block allocator: pin / release / free"] --- P1
    Alloc --- P2
    Alloc --- P3
    Alloc --- P4
```

Logical token positions are mapped to physical KV pages instead of reserving a maximum-length contiguous buffer per request. Shared full-prefix pages avoid recomputation where eligible. Reference counting, LRU eviction, fork/copy-on-write and allocator accounting protect against premature frees or mutation of shared pages. In the release workload, 1,024 blocks of 16 token slots are configured: capacity is pooled, not a guarantee that every request can occupy 16,384 tokens.

The scheduler can defer or preempt work when available pages or batch limits are insufficient. On idle, the validated invariant checks free + used pages equals capacity, request references are zero, and remaining occupied pages match the evictable prefix cache.

## Model and kernel path

```mermaid
flowchart TD
    Tokens["Input tokens / embedding"] --> Norm["RMSNorm"]
    Norm --> QKV["Q/K/V projections"]
    QKV --> RoPE["RoPE and GQA"]
    RoPE --> Attn["Paged attention / KV update"]
    Attn --> O["Output projection"]
    O --> Residual["Residual + RMSNorm"]
    Residual --> GateUp["Gate and up projections"]
    GateUp --> Act["SwiGLU"]
    Act --> Down["Down projection"]
    Down --> Next["Residual / next decoder layer"]
    Next --> Head["Final norm and LM head"]
    Head --> Logits["Logits"]
```

The model retains FP16 activations. Weight-only quantization changes transformer projection weight representation, not KV cache precision, embeddings, LM head, normalization or architecture. Native normalization and activation kernels reduce independent operations where enabled. Native paged attention is a separate tested path; the V10 comparison intentionally uses the existing non-native path for consistency with earlier runs.

```mermaid
flowchart TD
    Input["FP16 activations"] --> Dispatch{"Projection weight format and shape"}
    Dispatch -->|FP16| F["PyTorch linear"]
    Dispatch -->|INT8| I8["INT8 adaptive dispatcher: native or reference fallback"]
    Dispatch -->|INT4| I4["INT4 adaptive dispatcher"]
    I4 --> GEMV["GEMV for small M"]
    I4 --> GEMM["GEMM"]
    I4 --> SplitK["Split-K GEMM"]
    GEMV --> Result["Projection output"]
    GEMM --> Result
    SplitK --> Result
    I8 --> Result
    F --> Result
```

INT4 stores two signed values per byte: even K in the low nibble, odd K in the high nibble, range -7 to 7, zero padding in the final partial group, and per-output-row/group FP32 scales. The adaptive implementation selects validated shape-specific routes from a group-64 SM86 dispatch profile and supports tested fallback paths. INT8 uses signed per-channel weights and FP32 scales; adaptive INT8 can fall back to reference operations for unsupported shapes. Counts of activated native modules are not a guarantee that every forward selects the native kernel.

## Quantization and checkpoint lifecycle

```mermaid
flowchart LR
    FP["Original FP16 checkpoint"] --> Cal["Optional activation calibration"]
    Cal --> Quant["INT4 quantizer / mixed policy"]
    FP --> Quant
    Quant --> Packed["Packed weights + FP32 scales"]
    Packed --> Export["Safetensors + manifest + config/tokenizer assets"]
    Export --> Validate["Verify hashes, shapes, dtypes, padding"]
    Validate --> Direct["Direct materialization of packed model"]
    Direct --> Backend["Attach adaptive backends before capture"]
    Backend --> Serve["Inference / CUDA Graphs"]
```

V8 captures FP16 activation group Hessians, uses damped inverse-Hessian Cholesky factors, and compensates later columns within each group. This is **block-diagonal GPTQ-style quantization**, not the full GPTQ algorithm. Activation-weighted quantization is a diagonal second-moment scale-search approach, not full AWQ. Both methods preserve the same packed runtime representation.

The V9 loader builds a meta-device architecture, validates the checkpoint manifest, checks exact tensor names and shapes/dtypes, materializes the packed buffers and restores tied embeddings. The original FP projection tensors need not be loaded or requantized. The format is Isocline Infer-specific and uses no pickle; SHA-256 is an accidental-corruption check, not a digital signature.

## Code map

| Area | Implementation paths |
|---|---|
| HTTP, worker | `isocline_infer/server/app.py`, `worker.py`, `schemas.py`, `streaming.py` |
| Runtime | `isocline_infer/engine/scheduler.py`, `batch.py`, `batch_executor.py`, graph execution/sampling modules |
| KV memory | `isocline_infer/memory/block_allocator.py`, `paged_cache.py`, `prefix_cache.py`, `prefix_hash.py` |
| Model | `isocline_infer/models/qwen.py`, `decoder.py`, `attention.py`, `paged_attention.py`, `mlp.py`, `normalization.py`, `rope.py` |
| Weight quantization | `isocline_infer/models/quantization.py`, `int4_quantization.py`, `int4_calibration.py`, `int4_gptq.py` |
| Native dispatch | `isocline_infer/kernels/`, `isocline_infer/models/int4_native_model.py`, `native_mixed_quantization.py` |
| Persistence | `isocline_infer/models/quantized_checkpoint.py`, `weight_loader.py` |
| Evidence | `benchmarks/benchmark_release_serving.py`, regression tests, [release benchmark report](BENCHMARKS.md) |
