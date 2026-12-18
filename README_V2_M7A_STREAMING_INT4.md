# Isocline Infer V2-M7A: streaming INT4 large-model loading

> Historical milestone notes. The current repository already includes these changes. Do not reapply the old patch-installation commands; original hash-bound installers are archived under `history/v2_pre_rebrand/patches/`.

## Scope
The legacy INT4 loader uploads the full FP16 checkpoint before quantizing.
The new opt-in `int4_stream` loader creates the Qwen2 architecture on meta,
preflights all safetensors shard keys and shapes, materializes each decoder
weight a bounded number of output rows at a time, and quantizes with exactly
the existing symmetric maxabs W4A16 quantizer (default G64). It keeps the
packed tensors, FP32 scales, dense FP16 biases/norms/embedding/head. Tied head
aliases are checked/restored. It does not import GPTQ/AWQ checkpoints or
perform GPTQ calibration. No other weight mode or default changes.

The new loader can be used as:
```python
model=load_model("models/qwen-3b",weight_quantization="int4_stream")
```
Or opt in through ISOCLINE_INFER_WEIGHT_QUANTIZATION=int4_stream.
Set ISOCLINE_INFER_INT4_BACKEND=adaptive, ISOCLINE_INFER_INT4_GROUP_SIZE=64
and a validated G64 dispatch profile. Reference is still possible.
ISOCLINE_INFER_INT4_LOAD_ROWS controls floating projection rows per chunk (512
default). Installation does not require a native extension rebuild.

## Why FP16 KV for this stage
Qwen2.5 1.5B/3B use head dimension 128. Isocline Infer's native compressed KV
implementations were validated for dimension 64, so this stage deliberately
does not enable them. Native paged attention and fused activation/norm
extensions are also disabled for the larger benchmark to isolate geometry.
The existing vectorized PyTorch attention and CUDA Graph decode are used.
Larger architecture performance is not yet tuned. A post-load free-VRAM
budget reserves 768 MiB by default, with graph scratch and a 4096-token cap.
The estimate is not an OOM guarantee on Windows or under other GPU load.

## Validation
- CPU synthetic sharded tests cover exact state equivalence to the legacy
  quantizer, bfloat16 checkpoints, tied/untied heads, odd dimensions, malformed
  checkpoints, and budget math. GPU test compares actual packed prefill/decode.
- Benchmark first loads the existing 0.5B twice (one at a time) and requires
  exact full-state SHA256 equality, reporting load memory and time.
- For 1.5B and 3B it compares actual native projection execution vs the same
  packed buffers using reference dequantization; gate <=2% relative logit
  RMSE, top-1 equality and >=80% top-5 overlap on two prompts.
- Runs real packed generation with warmed graph decode for short B1/B4 and
  long 1024-token B1 (long decode can use eager fallback). Records prompt,
  decode and end-to-end TPS separately, output text/IDs, graph captures and
  replay counts, allocations/reservations, and repeat-token parity.
  These are offline executor metrics, not HTTP serving throughput or quantized
  vs original FP16 model accuracy measurements.

Download the official unquantized Qwen/Qwen2.5-1.5B-Instruct and
Qwen/Qwen2.5-3B-Instruct safetensors checkpoints, including tokenizer/config
assets. Downloads total approximately 9-10 GB for both. Local model paths can
be changed with --models and --baseline. Use the model's terms as applicable.
Do not download externally authored AWQ or GPTQ checkpoint variants for this
loader.

Install from repository root:
    python apply_streaming_int4_m7a.py --check
    python apply_streaming_int4_m7a.py
    python -m pytest tests/test_streaming_int4_m7a.py -v
    python -u -m benchmarks.benchmark_large_models_m7a

Send v2_m7a_tests.log, v2_m7a_benchmark.log, v2_m7a_summary.json. Benchmark can
take several minutes after weight download. Use --models models/qwen-1.5b
for the smaller first test if preferred.
