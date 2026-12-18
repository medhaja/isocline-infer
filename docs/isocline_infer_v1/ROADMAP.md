# Isocline Infer: scope and future work

## Current limitations

- **Portability:** V1's directly validated configuration is a single SM86 RTX 3060 Laptop GPU on Windows and one Qwen2.5-0.5B-Instruct model. Other models, GPU architectures, Linux deployments and multi-GPU execution need independent validation.
- **Selected quantization approaches:** INT4 uses the custom symmetric packed layout and group-64 dispatch profile; activation-weighted scale search is not full AWQ and block-diagonal compensation is not full GPTQ. No standard AWQ/GPTQ import compatibility is claimed. Unquantized embeddings/head and FP16 KV cache still consume memory.
- **Inference speed:** Custom GEMV/GEMM/Split-K kernels and adaptive policies are validated for selected shapes. Some routes use reference fallbacks. V10 results are not proof of universal performance superiority.
- **Quality:** Handwritten calibration/holdout text gives a limited fidelity smoke test, not a comprehensive accuracy or safety evaluation. A statistically robust language modeling/task benchmark remains desirable.
- **Serving comparison:** One trial per mode/workload, local clients, cold graphs included; native paged attention disabled for continuity with V6/V7 comparisons. No third-party inference-engine A/B measurement at matched settings.
- **Production readiness:** No assertion of multi-tenant security, authenticated public exposure, distributed capacity, autoscaling, long-duration burn-in, comprehensive SLOs or arbitrary OpenAI API support. Validate separately before real production exposure.
- **Checkpoint integrity:** SHA-256 checks detect changed bytes; they do not prove provenance or sign a release.

## Suggested V2 sequence

| Priority | Research/engineering task | Success measure |
|---|---|---|
| 1 | Repeat V1 fixed and varied workloads; larger independent quality corpus; profiling | Repeatable median/p95 throughput and latency, quality tradeoffs across samples |
| 2 | INT4 Tensor Core GEMM and autotuning on SM86 | Correctness against existing native/reference format; throughput gains by M,N,K shape |
| 3 | Quantized KV cache (INT8 first) | Reduced cache bytes/token, attention parity and end-to-end long-context quality |
| 4 | Speculative decoding with compatible draft model | Accepted draft tokens/step, exact greedy parity, end-to-end speed including draft overhead |
| 5 | Native attention benchmarking and further tiled/online-softmax kernels | Peak memory, latency, numerical correctness across context/batch shapes |
| 6 | Wider model support and standard quantized interchange | Explicit supported model/format matrix and regression coverage |
| 7 | Cross-platform and production hardening | Reproducible builds, authentication, cancel/failure recovery, soak tests and observability |

These are optional future milestones; none are required to claim the scoped V1 technical validation.
