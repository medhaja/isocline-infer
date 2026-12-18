# Isocline Infer namespace migration

This is a code and branding migration after the V2 validation, not a new
performance result. The original V2 evidence is byte-identical under the renamed
documentation directories; historical hash-bound installers are archived with
their original bytes. The full GPU regression and smoke matrix were rerun on the original development machine. Results and the outstanding startup reliability limitation are recorded below.

## Active identifiers

| Area | Current name |
|---|---|
| Repository | `isocline-infer` |
| Python imports | `isocline_infer` |
| Environment flags | `ISOCLINE_INFER_*` |
| Launcher | `run_isocline_infer_v2.py` |
| CUDA JIT extension names/cache | `isocline_infer_*` |
| New packed export directory | `checkpoints/isocline_infer_v9` |
| New packed manifest | `isocline_infer_checkpoint.json` |
| New packed tensors | `isocline_infer.safetensors` |

The local Conda environment is independent of the Python import namespace; keep
the existing working environment active. Renamed native extension names cause a
fresh build on the first CUDA run. Do not overwrite old compiled extensions.

Existing packed V9 checkpoints remain readable through the read-only
compatibility adapter. The default checkpoint directory falls back to the old
directory only when the new default is absent. Original tensor bytes, metadata,
manifest digests and asset checksums are not rewritten. New exports use the new
names. Do not mix both layouts in one checkpoint directory.

Existing environment flags using the previous prefix are not runtime
configuration for the renamed engine; set the new flags. The profile launcher
removes both old and new experiment flags from its own process before selecting
a profile.

## Post-rename validation (2026-12-19)

Owner-reported console results for runtime commit `fe63c69090a2bcb2c36f63499c24c94f0487e701`, on Windows, RTX 3060 Laptop GPU (6 GB), Python 3.12, PyTorch 2.15.0+cu132 and CUDA 13.2. This is a transcription of the reported run, not a new performance benchmark or a replacement of the original hashed evidence.

- Pytest: 2,557 passed + 43 subtests passed in 2,882.16 seconds (48:02). JUnit: 2,600 total, 0 failures, 0 errors, 0 skipped; exit code 0.
- Smoke: six profiles passed in the sequential run. The 3B profile failed during startup in that run and again in an isolated retry. An isolated diagnostic run with Python fault tracing enabled and no profile configuration change subsequently passed.
- All seven profiles therefore passed at least once (7 successes across 9 profile attempts). This does not establish startup reliability.

| Profile | Successful startup (s) | Generated tokens |
|---|---:|---:|
| small-fp16 | 58.30 | 16 |
| small-int8 | 22.20 | 16 |
| small-int4 | 22.08 | 16 |
| small-mixed-kv | 21.11 | 16 |
| small-gptq | 21.20 | 16 |
| medium-int4 | 30.54 | 16 |
| large-int4 (diagnostic retry) | 50.23 | 16 |

The 3B success log reports 252 native INT4 projections, group size 64, 512 quantization rows/chunk, two shards, FP16 KV cache, successful worker initialization, and batch-1 greedy CUDA graph capture. The failed runs ended after native extension loading without a Python traceback; the root cause is not established. Do not infer GPU or system memory exhaustion from the post-exit snapshot. No new throughput or memory comparison is claimed.

## Reproduce validation

From the repository root, with the existing Conda environment active:

```powershell
python docs/isocline_infer_v1/verify_release_evidence.py
python docs/isocline_infer_v2/verify_release_evidence.py
python docs/isocline_infer_v2/verify_launcher_smoke.py
python -m unittest discover -s tests -p test_v2_release_m10.py -v
python -m unittest discover -s tests -p test_rebranding_compatibility.py -v
python -u -m benchmarks.run_v2_m9_regression --junit isocline_infer_rebrand_regression.xml --output isocline_infer_rebrand_regression.json
python -u -m benchmarks.smoke_v2_launcher --profiles small-fp16 small-int8 small-int4 small-mixed-kv small-gptq medium-int4 large-int4 --output-dir isocline_infer_rebrand_smoke
```

The first three commands verify historical evidence, not new measurements.
Use a fresh smoke output directory; omit the GPTQ profile only if the packed
checkpoint is unavailable and disclose that omission. Keep the original V2 tag.
