# V3 mixed attention scheduler: numerical qualification

Measured on RTX 3060 Laptop SM86, Ubuntu, Torch 2.7.0+cu126, Qwen2.5-0.5B FP16,
commit f1b319130630c4d4b44bc4de960fae3c61852713, two reversed-order scheduler
sweeps, fixed output budgets, 150% of capacity queued. 45/45 GPU/regression
tests passed. Actual internal scheduler TPS, **not HTTP or competitor TPS**.

| Batch/context | Dynamic TPS | Mixed TPS | Mixed + isolation TPS |
|---|---:|---:|---:|
| 32/256 | 572.9 / 567.1 | 1151.9 / 1150.8 | 1173.5 / 1173.6 |
| 64/256 | 416.4 / 420.3 | 1620.6 / 1720.7 | 1781.0 / 1772.8 |
| 128/512 | 299.9 / 290.6 | 1216.0 / 1616.7 | 1513.3 / 1551.5 |

Mixed vs same-schedule dynamic: 32/256 passed experimental gate (48/48
exact sequences both sweeps); 64/256 drifted in 6/96 sequences; 128/512
drifted in 15/192 sequences and had unstable speedup. 128/512 second-sweep
mixed TTFT p95 6.84s vs 43.84s. No production qualification.

## Next experiment

Use `benchmarks.run_linux_dynamic_scheduler --mixed-parity-audit` to replay
every eligible real mixed batch of the dynamic workload with four alternatives:

* fused8: current block-table kernel
* fused4: same kernel with different warp/reduction geometry
* gathered: padded batch of PyTorch decode attention (no native dot/softmax)
* staged32: direct score/value kernels, PyTorch FP32 softmax, bounded 32 rows

Every alternative sees the same physical prefix and identical packed queries.
The original per-segment reference is run before and after all candidates.
Only its logits and KV history are committed by the scheduler. Full logits
must replay exactly after restoration. Separate decode/prefill statistics
include top-1 errors, margins and relative RMSE. The NLL target is the
reference greedy token, not ground-truth text. Timings include first-use/JIT,
exclude some diagnostic work and must **not** be presented as serving TPS.
The result is a localization experiment, not a quality or speed release gate.

Historical dynamic measured output SHA256 values (same workload):
* 32/256: fee53d8c6fd66c5e9305538b016b9877bbb6adcc74580279a3c8b992ed440f72
* 64/256: 147fe7ba4b3ff8ee57e2ba65622c9a797edc25a429856c8267a6112a4fb843a9
* 128/512: 60dfa913e3ee89d608e02a76c322f04958b767eeace4fee168a754cb42d1a00a

Compare canonical hash and workload hash before interpreting results. A
candidate with no same-history top-1 drift still requires full multi-step
natural generation, matched timing, broader quality and HTTP qualification.
No change to the serving defaults.
