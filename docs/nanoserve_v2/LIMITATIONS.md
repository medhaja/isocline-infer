# Limitations and V3 research roadmap

The validated target is a single Windows RTX 3060 Laptop GPU, local Qwen2.5
models, selected request shapes, and the tested software stack. No results from
this machine establish equivalence to vLLM, TensorRT-LLM, or another engine.
Memory numbers are tracked allocations/reservations rather than whole-device
measurements; laptop thermals, GPU clocks and competing processes can vary.

Quantization quality is based on finite logits, teacher-forced relative RMSE,
top-1 and top-5 smoke checks; it is not a perplexity benchmark, instruction
evaluation or guarantee of token-identical behavior. M9 measured exact token IDs
for 1.5B but only generated text/usage repeat parity for 3B HTTP trials, plus an
eight-token 3B finite generation preflight. One 1.5B concurrent long case
failed repeat parity. Single-admission is a conservative mitigation, not proof
that all requests are deterministic.

The large benchmark used 16 output-token caps and ~1,155-token long prompts,
not a full 32k-context stress test. Short graph contexts are bounded; the new
3B launcher caps inputs at 1,400 and output at 64. Larger values or mixed
concurrency need new capacity and quality tests. M9 measured aggregated
throughput and timing under its own shaped workloads, not general SLAs.
The local API lacks validated public authentication/rate-limiting, tenant
isolation, multi-GPU distribution, and distributed fault recovery.

M10 initial sequential smoke passed six profiles; the 3B profile exited during
startup. An isolated retry passed. Without the underlying child-server error log,
no causal diagnosis or permanent fix is claimed. Longer repeated startup and
soak testing remains a reliability improvement opportunity.

## Optional V3 (not required for V2 closure)

1. Debug cross-batch/chunking numerical drift and near-tie token instability,
   with per-step logits tracing and adversarial long workloads.
2. Add larger held-out quality/perplexity datasets and controlled quantization
   accuracy vs speed Pareto studies; revisit combined INT4+INT8 cache.
3. Profile bottlenecks with CUDA/Nsight tools, then optimize measured decode
   or prefill paths; revisit D128 and tensor tiled dispatch only with quality gates.
4. Compare against third-party inference engines on truly matched hardware,
   checkpoints, precision, workload shapes, sampling and quality.
5. Explore deeper runtime features (larger models/context, speculative graphs,
   mixed caches beyond D64, production hardening or multi-GPU) as separate
   milestones with explicit acceptance criteria.

Stop feature expansion for V2: review the completed smoke evidence and release the
already-developed engine. None of the roadmap items is a missing V2 deliverable.
