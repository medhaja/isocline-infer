# Isocline Infer namespace migration

This is a code and branding migration after the V2 validation, not a new
performance result. The original V2 evidence is byte-identical under the renamed
documentation directories; historical hash-bound installers are archived with
their original bytes. The full GPU regression and smoke matrix must be rerun
on the original development machine before a post-rename release.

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

## Validate before merging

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
