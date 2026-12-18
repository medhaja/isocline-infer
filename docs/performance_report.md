## Experiment: Reducing transformer execution overhead using CUDA Graphs

**Hardware:** NVIDIA RTX 3060 Laptop GPU, 6 GB VRAM  
**Model:** Qwen2.5-0.5B-Instruct  
**Precision:** FP16  
**Runtime:** Isocline Infer custom PyTorch transformer  
**Operating system:** Windows  
**Batch size:** 1  
**Input shape:** [1, 1]  
**Measured iterations:** 100

| Execution mode | Latency | Throughput |
|---|---:|---:|
| PyTorch eager | 165.520 ms | 6.04 iterations/s |
| CUDA Graph replay | 6.194 ms | 161.44 iterations/s |

### Results

CUDA Graph replay achieved a 26.72× forward-pass speedup and a 96.26% reduction in amortized execution latency.

### Interpretation

The results indicate substantial eager execution and kernel submission overhead in the current Isocline Infer implementation. Capturing and replaying the transformer workload significantly reduces this overhead.

### Limitations

This experiment measures fixed-shape transformer forward passes without historical KV cache, token sampling or streaming. It does not represent end-to-end autoregressive generation throughput.

Further experiments are required to isolate Python overhead, CUDA driver overhead, GPU scheduling behavior and kernel execution time.

### Next steps

Implement a preallocated contiguous KV cache, GPU-resident position tracking and graph-compatible incremental decoding. Measure end-to-end generation performance across multiple context lengths.

## Experiment 6: Graph-Compatible KV-Cached Incremental Decoding

### Objective

Evaluate the impact of preallocated KV cache storage and CUDA Graph execution on incremental LLM inference.

### Experimental configuration

- GPU: NVIDIA RTX 3060 Laptop GPU, 6 GB VRAM
- Model: Qwen2.5-0.5B-Instruct
- Precision: FP16
- Operating system: Windows
- Batch size: 1
- Prompt lengths: 32–2,048 tokens
- Incremental decode steps: 64
- Trials: 5 per configuration
- Statistic: Median across trials

### Results

| Execution strategy | Mean decode throughput |
|---|---:|
| Dynamic KV cache | 7.97 tok/s |
| Static KV cache | 7.49 tok/s |
| Static KV cache + CUDA Graph | 116.22 tok/s |

Peak graph-based decode throughput reached 137.99 tokens/sec at a 512-token context, achieving a 17.50× speedup over dynamic-cache execution.

Across all six tested workloads, graph-based execution exceeded 100 tokens/sec.

### Engineering findings

- Preallocation eliminated historical KV cache copying and stabilized cache memory addresses.
- Static caching alone did not improve throughput because of fixed-capacity attention and associated overhead.
- CUDA Graph replay dramatically reduced eager execution overhead.
- Static caching reduced incremental decode-time additional memory allocation by up to 45.4%.
- GPU-resident position tracking enabled stateful graph replay without changing execution shapes.

### Limitations

The benchmark uses predetermined continuation tokens and excludes sampling, streaming and graph capture time. Reported throughput is incremental model execution throughput, not end-to-end text generation throughput.

Graph-private memory allocations are included in the measurement baseline. Zero additional allocation during replay does not indicate zero total memory consumption.

### Next steps

Integrate reusable CUDA Graph execution into autoregressive generation, measure sampling overhead, optimize prefill and implement block-based KV memory management.

## Experiment 9: Continuous Batching and Multi-Request Serving

### Objective

Evaluate the scalability of packed transformer execution, continuous batching, chunked prefill and shared paged KV memory across multiple concurrent inference requests.

### Configuration

- GPU: NVIDIA RTX 3060 Laptop GPU, 6 GB VRAM
- Model: Qwen2.5-0.5B-Instruct
- Precision: FP16
- Workload: 32 requests, each generating 32 output tokens
- Prompt lengths: 32, 128, 256 and 512 tokens
- Total output: 1,024 tokens
- Concurrency limits: 1, 2, 4, 8, 16 and 32
- KV pool: 1,024 physical blocks, 16 tokens per block
- Prefix caching: Disabled
- Execution: PyTorch eager with packed transformer operations
- Trials: Three per configuration

### Results

| Concurrency | Aggregate TPS | Median TPOT (ms) | Forward calls |
|---:|---:|---:|---:|
| 1 | 7.70 | 121.81 | 1,056 |
| 2 | 12.65 | 151.74 | 536 |
| 4 | 20.32 | 181.95 | 282 |
| 8 | 26.78 | 268.00 | 145 |
| 16 | 30.30 | 453.98 | 83 |
| 32 | 32.83 | 628.34 | 64 |

### Engineering findings

- Continuous batching improved aggregate output throughput by 4.26×.
- Transformer forward invocations decreased by 93.94%.
- Total workload completion time decreased by 76.54%.
- Peak PyTorch allocated memory increased by only 0.66% across the tested concurrency range.
- No memory-pressure preemptions occurred.
- Throughput scaling exhibited diminishing returns beyond concurrency 8–16.
- Increasing concurrency improved queue-inclusive TTFT but degraded per-request TPOT.

### Suspected bottleneck

Although transformer projections and MLP operations are packed across requests, attention remains a per-request Python loop using gather-based KV reads. This likely increases eager kernel dispatch overhead as concurrency grows. Profiling is required to quantify its contribution.

### Next steps

Implement vectorized batched decode attention, persistent GPU batch metadata, reusable paged CUDA Graph execution and batch-size graph buckets. Compare optimized execution against the existing eager scheduler using identical workloads.