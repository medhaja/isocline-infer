# Reproduce on the validated development machine

Prerequisites: full Isocline Infer source tree, an activated Conda environment
(the local name is your choice), local CUDA-compatible build environment as used for the previous
patches, native extensions or their build dependencies, and dispatch profile
`int4_dispatch_sm86_g64.json`. Run from the Isocline Infer repository root.
Local source weights are not distributed in this patch:

- `models/qwen-0.5b` (Qwen2.5-0.5B-Instruct)
- `models/qwen-1.5b` (Qwen2.5-1.5B-Instruct)
- `models/qwen-3b` (Qwen2.5-3B-Instruct)
- Optional `checkpoints/isocline_infer_v9/gptq_block` created by the existing V9 tool.

## M10 verification

```powershell
# Activate your existing Python/CUDA development environment first.
python docs/isocline_infer_v2/verify_release_evidence.py
python -m unittest discover -s tests -p test_v2_release_m10.py -v
python -u -m benchmarks.smoke_v2_launcher --profiles small-fp16 small-int8 small-int4 small-mixed-kv small-gptq medium-int4 large-int4 --output-dir v2_m10_smoke
```

The smoke harness starts one new process per profile on loopback port 8010
(default), checks health, generates up to 16 output tokens and verifies
completion/usage/idle counters, then stops only the child it launched.
It does not silently switch profiles or terminate an already-running server.
The run creates a fresh output directory with per-profile logs and summary.json.
Use a different output directory for retry. If GPTQ assets are unavailable,
omit small-gptq from the explicit profile list. Smoke validates integration,
not long-context model accuracy or throughput. Run M9 for performance evidence.

## M9 reproduction

```powershell
python -u -m benchmarks.run_v2_m9_regression
python -u -m benchmarks.benchmark_release_matrix_m9 --repeats 2 --output-dir v2_m9_repro_runs --output v2_m9_repro_summary.json
```

The M9 benchmark expects the original M4C quality summary in the repo root
(`v2_m4c_quality_summary.json`); a verified copy is in the evidence folder.
It runs the combined INT4-weight quality suite, 12 fresh small-model HTTP
workloads and large-model generation preflight plus two measured waves per case.
Run with no other GPU workload where possible; startup is excluded from HTTP
timing. M9 uses the existing original run_server.py and benchmark-local
audited workers for large cases. Do not conflate new launcher smoke with M9.

## Run a model

In terminal 1:

```powershell
python run_isocline_infer_v2.py --profile large-int4 --dry-run
python -u run_isocline_infer_v2.py --profile large-int4
```

In terminal 2:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
$body = @{model="qwen2.5-3b"; messages=@(@{role="user";content="Explain PagedAttention in a sentence."}); temperature=0; max_tokens=32; stream=$false} | ConvertTo-Json -Depth 5
Invoke-RestMethod -Uri http://127.0.0.1:8000/v1/chat/completions -Method Post -ContentType "application/json" -Body $body
Invoke-RestMethod http://127.0.0.1:8000/metrics
```

Stop the server before switching profiles. Use --model-path, --dispatch and
--checkpoint if your assets are stored elsewhere. The launcher validates geometry,
checks the RTX 3060 Laptop GPU, requires native INT4/INT8 projections as applicable
and verifies the selected cache class. Asset shape checks do not establish
checkpoint authenticity; use the same trusted local model weights as M9.
Prefix sharing is enabled for small profiles only.
