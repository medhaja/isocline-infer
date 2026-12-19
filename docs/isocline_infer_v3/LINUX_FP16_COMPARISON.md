# Linux FP16 comparison: Isocline Infer vs vLLM

## Owner-run compatibility evidence (2026-12-20)

Ubuntu 22.04.5, Linux 6.8.0-138-generic, NVIDIA 580.178.04, CUDA Toolkit
12.6, GCC 11.4, RTX 3060 Laptop GPU (6 GiB, 80 W reported limit).
Both engines use Python 3.12 and PyTorch 2.7.0+cu126 in the existing
vllm-test environment, vLLM 0.9.1 and Transformers 4.52.4.
Identical Qwen2.5-0.5B-Instruct HF snapshot
7ae557604adf67be50417f59c2c2f167def9a775.

- vLLM HTTP nonstream smoke: 37 prompt + 64 completion tokens, length finish.
  Engine initialization 39.97 s; GPU-wide memory 5141 MiB at the sampled
  ready/request state, including a much larger default KV pool. No TPS.
- Isocline Infer (commit b5152699c664794bc935ccd5b9e2cfe7da3cbefc):
  nine host launcher tests passed; RMSNorm CUDA extension compiled with
  GCC/nvcc and loaded as a Linux .so. FP16 profile smoke passed (16 generated
  tokens, length finish, 134.14 s startup including compilation).
  No comparable performance data or claim yet. INT4 profile requires a
  Linux/PyTorch-specific dispatch calibration before use.

## Matched-capacity track

This new opt-in benchmark does not modify runtime or default configurations.
It starts one server at a time on local port 8011. Same snapshot, FP16
weights/KV, max 32 running sequences, 256 batched tokens, 16-token blocks,
1024 GPU blocks (16,384 KV token slots requested), disabled prefix cache
and a 2048-token combined context cap. vLLM chunked prefill is enabled;
the internal scheduling and graph strategies are intentionally engine
specific. vLLM's generation config is set to vLLM defaults to prevent
implicit HF repetition penalties in the greedy workload. Check the emitted
server logs to confirm capacity and actual runtime options; the script does
not independently parse/verify vLLM internal cache counters.

Default workload: prompt 128 tokens, output cap 32, C=1,4,16,32,
32 measured requests per trial, two trials, with a separate C-request
warmup before each measured wave. Closed-loop concurrency, no fixed
arrival rate. User requests are synthesized deterministically with
an explicit system message and exact chat token lengths verified against
the local tokenizer; same saved manifest, including distinct warmups,
for both engines. No EOS suppression because the existing Isocline
HTTP API has no such option. Actual token counts and finish reasons are
required. Speed ratios are only emitted when all requests in both engines
reach the cap and match the exact expected input token counts in both
repeats. Early stops are retained as nonqualified rather than discarded.
A failure or prompt mismatch stops that engine's trial and saves evidence.

The measured aggregate output tokens/s is successful output usage divided
by the measured wave's wall time; includes HTTP, tokenization, queuing
within the engine, detokenization and streaming. Per-request TTFT is from
HTTP send to first nonempty text delta (not necessarily the first model
token), and post-first time per token is a streaming-based estimate,
not individual GPU inter-token latency. P95 is nearest rank. Client queue
time outside the concurrency semaphore is included in aggregate wall time
but not the per-request latency. Output text hashes are recorded, but
cross-engine exact text parity is not required or claimed.

GPU samples once per second are whole-device occupancy in MiB, temperature,
power and SM clock; sampled maximum is not allocator peak memory or
guaranteed instantaneous VRAM peak. Background processes can influence
those measurements. No clocks or power limits are changed. The default
engine order is vLLM then Isocline; thermal/order effects are not eliminated.
Run a second comparison in reverse order before claiming small differences.
No Windows vs Linux speed ratio is reported because environments and
GPU power limits differ. This is a controlled capacity track, not a
comparison of each engine's maximally tuned production setup.

## Run

On the owner Linux environment, from the repo root:

```bash
conda activate vllm-test
export CUDA_HOME=/usr/local/cuda-12.6
export PATH="$CUDA_HOME/bin:$PATH"
export CUDA_VISIBLE_DEVICES=0
export TORCH_CUDA_ARCH_LIST=8.6
export MAX_JOBS=1
export MKL_THREADING_LAYER=GNU
unset MKL_SERVICE_FORCE_INTEL
export TORCH_EXTENSIONS_DIR="$HOME/.cache/torch_extensions/isocline_linux_cu126"
python -m unittest discover -s tests -p test_cross_engine_benchmark.py -v
python -u -m benchmarks.run_linux_fp16_comparison \
  --model-path models/qwen-0.5b \
  --output-dir "$HOME/inference-benchmarks/fp16_comparison_$(date +%Y%m%d_%H%M%S)"
```

Preserve the workload, per-engine launch metadata, raw SSE-derived request
records, GPU samples, server logs and summary. The generic client can be
reused for another local OpenAI-compatible server using the same manifest:

```bash
python -m benchmarks.benchmark_cross_engine --url http://127.0.0.1:8011 \
  --model qwen2.5-0.5b --manifest /path/to/workload.json --output new_report.json
```

Sixteen host tests cover manifest determinism, SSE parser, accounting,
qualified comparisons, launch flag construction, MKL threading configuration
and a mock loopback HTTP wave. Actual CUDA/HTTP
runs, vLLM 0.9.1 flag compatibility, tokenizer lengths and GPU sampling
remain owner-run validation. SGLang is not installed or included in the
initial orchestrated run.

### Linux Conda MKL/OpenMP startup issue

The owner's initial comparison passed all 15 original host tests but
the CUDA probe child exited before either server started: mkl-service
reported that MKL_THREADING_LAYER=INTEL conflicted with libgomp. The
parent's transformers/NumPy import can introduce the inherited setting.
The runner now selects the GNU threading layer before numeric imports
and children, removes any inherited MKL_SERVICE_FORCE_INTEL override
rather than suppressing the conflict, and records the setting in the
summary. This applies equally to both benchmark servers and does not
modify the user's Conda packages or shell configuration. No GPU timing
or performance result exists from the failed initial attempt.
