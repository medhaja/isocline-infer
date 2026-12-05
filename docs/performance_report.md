## Experiment: Reducing transformer execution overhead using CUDA Graphs

**Hardware:** NVIDIA RTX 3060 Laptop GPU, 6 GB VRAM  
**Model:** Qwen2.5-0.5B-Instruct  
**Precision:** FP16  
**Runtime:** NanoServe custom PyTorch transformer  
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

The results indicate substantial eager execution and kernel submission overhead in the current NanoServe implementation. Capturing and replaying the transformer workload significantly reduces this overhead.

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