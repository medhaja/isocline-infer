# Isocline Infer V6 — controlled serving precision comparison

> Historical milestone notes. The current repository already includes these changes. Do not reapply the old patch-installation commands; original hash-bound installers are archived under `history/v2_pre_rebrand/patches/`.

This adds an orchestration benchmark, not inference engine or kernel changes.
Requires the already working V5 loader integration, measured group-64 profile,
existing run_server.py, and existing benchmarks/benchmark_padded_graph.py.
Stop any other Isocline Infer server before running. No other process is killed.
The harness starts one server child at a time, checks health and graph settings,
runs the same old HTTP workload, then terminates only that child.

Historical conditions recovered from fp16/int8_context_ratio_3 logs:
64 requests, concurrency 32, seed 42, interval .12s (benchmark defaults,
confirmed requested token sum 6400), graph registry 12, max context padding
ratio 3, reusable metadata, greedy graph replays, prefix cache, 1024 KV blocks
at 16 tokens, 32 running requests. The native RMSNorm/residual RMSNorm/SwiGLU
flags are enabled; the native paged-attention flag is deliberately disabled
in all three modes, matching the earlier available optimized INT8 startup
log insofar as it did not announce native paged attention. Exact historical
thread count and all settings cannot be proven from the ratio logs; this is a
fresh controlled comparison, not a claim of byte-identical historical settings.
Default server threads 1; same flags, same config, fresh server per precision.

The program checks ServerConfig and does not modify it. If you get a preflight
error, inspect the settings; do not blindly overwrite your config. Expected
max_running_requests=32, num_blocks=1024, block_size=16,
enable_prefix_cache=True, request_timeout_seconds>=180. Current config and
benchmark settings are saved in the manifest, per-run flags in env logs.
No warmup requests; graph captures included just like the prior benchmark.
Requests may finish early if generated EOS differs between precisions;
report actual tokens and flag a workload that did not use all 6400 tokens.
The tool checks graph replay, token accounting, failure counts, idle ownership,
and activation of native INT4/INT8. TTFT remains the existing benchmark's
first-text proxy. Actual HTTP metrics are measured only on target laptop.

Run from repo root:
```powershell
python -m unittest discover -s tests -p test_precision_serving_benchmark.py -v
python -u -m benchmarks.benchmark_precision_serving --repeats 1
```
For a more reliable result (especially if deltas are within a few percent):
```powershell
python -u -m benchmarks.benchmark_precision_serving --repeats 3 --output-dir precision_serving_ab_v6_repeat
```
Three repeats rotate mode order across sweeps; default 10 seconds between runs.
Upload the output ZIP (contains server logs, benchmark logs, manifest,
per-trial flags, results JSON/CSV and summary JSON). Partial results are
archived on benchmark failure as well. Existing results are never overwritten.
Each server log is retained for native activation and troubleshooting.

Authoring verification: seven offline orchestration/parser tests, successful
parsing of historical FP16/INT8 ratio-3 benchmark logs, Python syntax and ZIP
integrity. No actual serving execution on authoring host.
