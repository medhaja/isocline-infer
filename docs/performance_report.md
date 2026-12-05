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