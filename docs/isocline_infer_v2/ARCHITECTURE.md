# Architecture

## Request and token path

```text
HTTP chat/completion + SSE
    -> inference worker / request queue
    -> continuous batching scheduler
    -> chunked prefill / decode batch
    -> paged allocator, prefix cache, ownership + copy-on-write
    -> Qwen transformer (RMSNorm, RoPE, GQA, SwiGLU)
         -> FP16 / adaptive INT8 / adaptive INT4 weight projections
         -> reference / native attention, selected KV representation
    -> CUDA Graph replay when batch / context shape eligible
         -> otherwise eager execution
    -> GPU sampling / incremental detokenization
    -> SSE or non-streamed completion + usage
```

V1 implements request state transitions, allocation/reference counting, prefix
cache eviction, batching and preemption, padded/batched CUDA Graph replay,
greedy graph handling, CUDA native RMSNorm/residual RMSNorm/SwiGLU/paged
attention and INT8/INT4 projections with GEMV, GEMM, split-K and adaptive
dispatch. V1 checkpoints use Isocline Infer-specific packed Safetensors,
with activation-weighted and block-diagonal GPTQ-style compensation.

## V2 increments

| Milestone | Implementation and disposition |
|---|---|
| M1/M2 | Tensor-core tiled INT4 candidate and dispatch overlay; experimental, not enabled by release profiles |
| M3A–C | Reference/native grouped INT8 KV with persistent cache storage; FP16-weight smoke qualified, combined INT4-weight G32 gate failed |
| M4A–C | Packed KV experiments; selected K8-G8 / affine V4-G16 cache has native CUDA write/gather/decode and passes combined INT4-weight smoke |
| M5A/B | Speculative decoding with graph experiments; offline exact parity/speedup in selected cases; mixed-weight B4 parity issue, experimental |
| M6A/B | PyTorch SDPA/FlashAttention-backed prefill with explicit guarded policy for dense FP16; not a custom FlashAttention CUDA kernel; release profiles keep reference prefill |
| M7A | Shard-aware streaming INT4 weight conversion with G64 adaptive native projections and bounded row tiles |
| M7A1 | FP32 attention dot products, softmax and value accumulation for overflow-sensitive 1.5B model |
| M7B | Bounded context-graph buckets (512 default, opt-in 1024/2048), long context batch limit 4 and fallback |
| M8A/B | Direct split-KV native D128 CUDA attention and audited HTTP exact-token comparison; experimental due to output drift and uneven serving speed |
| M9 | Full regression, fixed-token precision/cache matrix, quality gates, large models and repeat audits |
| M10 | Additive evidence pack, documented profiles and launcher smoke test |

## Model geometry and cache

| Local model | Layers | Hidden size | Query heads | KV heads | Head dimension |
|---|---:|---:|---:|---:|---:|
| Qwen2.5-0.5B | 24 | 896 | 14 | 2 | 64 |
| Qwen2.5-1.5B | 28 | 1536 | 12 | 2 | 128 |
| Qwen2.5-3B | 36 | 2048 | 16 | 2 | 128 |

The compressed cache kernels used in selected release comparisons target the
0.5B D64 geometry. Larger models use ordinary FP16 KV and streaming INT4
weights. D128 native attention is separate and remains experimental.

Small-model M9 pools contain 1024 blocks of 16 tokens (16,384 slots).
For ordinary FP16, the key + value storage is 192 MiB:
24 layers × 16,384 slots × 2 KV heads × 64 dimensions × 2 tensors × 2 bytes.
Measured grouped INT8 G32 and mixed KV pools are 108 and 96 MiB respectively,
including their quantization metadata. Runtime scratch/graph overhead is separate.
Large models use 384 blocks of 16 tokens (6,144 slots), prefix reuse disabled
in M9. Context bucket cap is a graph eligibility constraint, not the model's
maximum context window. Eager fallback is expected beyond the eligibility bound.
