# Isocline Infer V2-M4A — packed INT4/mixed KV reference

> Historical milestone notes. The current repository already includes these changes. Do not reapply the old patch-installation commands; original hash-bound installers are archived under `history/v2_pre_rebrand/patches/`.

Requires the validated V2-M3C installation. Adds a PyTorch reference data plane with
actual two-nibbles-per-byte storage, independent FP32 per-group K/V scales, prefix
copy-on-write, normal decode integration and CUDA Graph compatible fixed-shape
operations. No new CUDA extension; no weight-quantization changes.

| Opt-in ISOCLINE_INFER_KV_CACHE_DTYPE | K/V | Group | KV pool (MiB)* | Saving vs FP16 |
|---|---:|---:|---:|---:|
| fp16 | 16/16 | — | 192 | 0% |
| int8_g32 (prior M3C native) | 8/8 | 32 | 108 | 43.75% |
| int4_g16 | 4/4 | 16 | 72 | 62.5% |
| int4_g8 | 4/4 | 8 | 96 | 50% |
| k8v4_g16 | 8/4 | 16 | 96 | 50% |
| k4v8_g16 | 4/8 | 16 | 96 | 50% |

*24 layers, 2 KV heads, 64 channels, 1024 × 16 public tokens, not including scratch,
temporary tensors, weights, allocator overhead or CUDA Graph memory. Reference path
can be substantially slower than fused FP16/INT8 kernels; these are capacity
calculations, not measured end-to-end VRAM savings.

## Validation (PowerShell from Isocline Infer project root)

After extracting this ZIP into the existing repository, use the guarded installer:
```powershell
python .\apply_packed_kv_m4a.py --check
python .\apply_packed_kv_m4a.py
python -m pytest .\tests\test_packed_kv_reference_m4a.py -v
python -u -m benchmarks.benchmark_packed_kv_m4a
python -u -m benchmarks.benchmark_packed_kv_quality_m4a
```

The installer prechecks hashes for the three entry points and saves a
`.before_packed_kv_m4a` backup per modified file, and is idempotent.
If a hash differs, stop and provide the error/current source rather than forcing it.

The tests cover CPU and CUDA quantization, exact nibble ordering, bounds, memory,
reordering, CUDA attention vs FP32 reference, prefix COW, replay with changing
metadata and default FP16. The synthetic microbenchmark measures eager write/decode
on realistic shapes; it reports attention drift rather than incorrectly demanding
FP16 numerical parity from compressed storage.

The paired Qwen teacher-forced comparison uses the same three prompts and 8 steps
as M3C, FP16 weights in every arm, requires actual graph replay, and keeps all
existing quality gates (max raw relative logit RMSE <= 12%, top1 >= 90%, top5 >= 95%).
It writes v2_m4a_quality_summary.json. A candidate failing quality is not eligible
for M4B native optimization. If no candidate passes, the script still reports
all measured results rather than treating an informative negative result as a
technical failure. These are smoke tests, not broad language-model quality.

Dispatch remains FP16 by default. Do not enable a packed experimental mode for
production solely on the basis of this microbenchmark. Return the tests,
benchmark, quality logs, and JSON summary for analysis.
