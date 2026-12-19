# Investigating intermittent 3B startup

The post-rebrand regression passed 2,557 tests plus 43 subtests. Six serving
profiles initially passed; the streaming INT4 3B server exited twice during
startup, then passed a third diagnostic launch. The root cause is still unknown.
The purpose of this change is observability and repeat qualification, not a
claimed crash fix or a new throughput result.

## Run host-only checks

```powershell
python -m unittest discover -s tests -p test_startup_diagnostics.py -v
```

## Reproduce on the RTX 3060 machine

Activate the existing Conda environment and initialize CUDA/MSVC if required
using your known working toolchain setup. Run from the project root with no
other server on port 8010. Choose a fresh output directory for each command.

```powershell
python -u -m benchmarks.smoke_v2_launcher --profiles large-int4 --repeats 5 --keep-going --startup-timeout 600 --interval 5 --startup-trace --output-dir startup_3b_trace
```

The harness starts a distinct process on each trial, enables Python fault
handling, records normal and abnormal exit codes (including the 32-bit
hexadecimal representation), retains the final complete startup breadcrumb on
failure, keeps all trial logs, and exits nonzero if any trial fails. It never
terminates a pre-existing server on an occupied port. Trace mode prints stages
of model loading, individual packed and dense tensors, native activation,
tokenizer, executor and worker initialization. No extra CUDA synchronization
or numerical/quantization changes were introduced by tracing.

Logs and `summary.json` are in the output directory, with subdirectories
`trial_01` through `trial_05`. A final breadcrumb localizes where reporting
stopped; it is not proof that the next operation was the cause of a CUDA or
native failure. Fault handling and synchronous log writes may perturb timing.

If every traced trial passes, run a separate five-trial set without startup
breadcrumbs (omit `--startup-trace`) to check whether the failure remains
observable with fewer diagnostics. Neither set alone proves reliability.
Preserve failed trial logs and report all attempts; never replace failures with
successful retries or infer a root cause from post-exit memory snapshots.
