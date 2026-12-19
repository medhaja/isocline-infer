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

## Requested matched-capacity track

This new opt-in benchmark does not modify runtime or default configurations.
It starts one server at a time on local port 8011. Same snapshot, FP16
weights/KV, max 32 running sequences, 256 batched tokens, 16-token blocks,
1024 GPU blocks (16,384 KV token slots requested), disabled prefix cache
and a 2048-token combined context cap. vLLM chunked prefill is enabled;
the internal scheduling and graph strategies are intentionally engine
specific. vLLM's generation config is set to vLLM defaults to prevent
implicit HF repetition penalties in the greedy workload. Check the emitted server logs to confirm actual runtime options. The
runner now verifies post-initialization vLLM capacity and Isocline scheduler
metrics before labeling a comparison capacity-matched. Merely requesting an
override is not proof of realized capacity.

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

Nineteen host tests cover manifest determinism, SSE parser, accounting,
qualified comparisons, launch flag construction, MKL threading configuration
a mock loopback HTTP wave, and capacity-verification mismatch cases. Actual CUDA/HTTP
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

## Owner-run FP16 comparison (December 20, 2026)

Measured benchmark commit: 80111fcab1a842fc7e55d4dd90ab47bb14e8b132.
Archive SHA-256: 154592f0dd2a6813b9eb184f77af1799ae5e401a611a6b1ed1af5a6846debf23.
Canonical workload SHA-256: d116fcf311137eebcd288767a81e70c2824122b42364883fea3c2acff4cf6374.

Both reports complete, same workload digest, all eight measured waves per
engine fixed-output-budget qualified; 256/256 successes (8,192 generated
tokens and 32,768 input tokens) per engine, 106 successful warmups each.
Every measured request reported exactly 128 input and 32 output tokens
and length finish. No request failures or early EOS. Two trials per
concurrency, median of trial rates below. These are owner-supplied results,
not cloud GPU measurements.

| Concurrency | vLLM output TPS | Isocline output TPS | Isocline/vLLM | vLLM median trial TTFT p50 (ms) | Isocline median trial TTFT p50 (ms) |
|---:|---:|---:|---:|---:|---:|
| 1 | 184.75 | 140.95 | 0.763 | 15.15 | 25.25 |
| 4 | 585.94 | 348.29 | 0.594 | 29.26 | 68.48 |
| 16 | 1499.96 | 527.33 | 0.352 | 64.40 | 182.78 |
| 32 | 1698.34 | 475.17 | 0.280 | 247.03 | 625.90 |

GPU-wide observed samples: vLLM 5139 MiB peak (79 samples), Isocline
1801 MiB peak (45 samples). Both sampled idle baselines 72 MiB.
These are sampled GPU-wide totals, not peak allocated tensor memory.
Reported startup including profile-specific cache/compilation state:
vLLM 59.02 s, Isocline 7.00 s; not a matched cold-start comparison.
Both reached approximately 80 W in sampled power. Fixed engine order and
different compilation/clock histories remain limitations.

**Capacity check failed retrospectively.** vLLM 0.9.1 V1 logs claimed an
override from 18,220 blocks to 1,024 but then reported 291,520 KV tokens and
the initialized block count of 18,220, consistent with 16 tokens per block.
Isocline's printed launcher configuration requested 1,024 blocks (16,384
tokens); its runtime metrics were not collected in this initial run.
The successful completion of all requests proves equivalent token workloads,
not equal KV capacity. Neither the smaller Isocline GPU memory footprint
nor the throughput ratio is a matched-capacity efficiency claim. The
updated runner preserves workload-qualified ratios but explicitly separates
`matched_capacity_qualified` and records the actual post-init values or
unverified status; additional capacity-gated GPU validation is pending.
The observed maximum theoretical demand at C32 (32*160=5120 tokens)
is below both configured pools, but this by itself does not identify the
source of the throughput gap.

The Isocline rate plateau and drop from C16 to C32 motivate profiling
the scheduler, graph replay, prefill and decode attention. vLLM logs show
V1 FlashAttention and Inductor graph compilation; Isocline uses the
existing native norm/SwiGLU paths with its reference attention profile.
These are observed implementation differences, not proven bottlenecks.
Next compare SGLang on the *same saved workload*, then test attention
and scheduling changes independently using repeated qualified runs.

## SGLang extension (owner-run validation pending)

The owner installed SGLang 0.4.9.post6 in the separate `sglang-bench`
Conda environment and passed import checks (Torch 2.7.1+cu126, RTX 3060
Laptop). Keep the original `vllm-test` environment as the HTTP client
and leave the existing two engines' packages untouched.

Run `python -m benchmarks.run_sglang_comparison` with
`--baseline-dir` pointing to the saved FP16 comparison folder,
`--model-path models/qwen-0.5b`, `--sglang-python` pointing to the
separate environment's executable, and a fresh `--output-dir`.
The original workload and snapshot identity are checked against both
baseline reports before launching. The launcher saves the server log,
startup time, sampled GPU-wide VRAM/power/clocks, actual scheduler token
capacity (if found), and all three report files. It shuts down only its
own process group. It reports failures instead of silently dropping trials.

SGLang is pinned to the compatible release; flags were checked against
[tagged server arguments](https://github.com/sgl-project/sglang/blob/v0.4.9.post6/python/sglang/srt/server_args.py).
It uses FP16 weights/KV, 2048 context, 32 running requests, chunked
prefill 256, 16-token pages, a requested 16384-token KV pool, FlashInfer
attention/sampling and enabled CUDA Graphs (max batch 32). Radix cache
is disabled. The 0.70 static memory fraction is a SGLang-specific
allocation parameter, not equivalent to vLLM's GPU utilization fraction.
The tagged SGLang implementation also defines the actual prefill-batch
bound as at least the model context length even with
`--max-prefill-tokens 256`. Do not claim matched batching policy.
If FlashInfer fails on the owner system, an explicit, separately
recorded `--attention-backend triton` run uses Triton/PyTorch sampling;
there is no silent fallback. No SGLang GPU results are yet available.

The comparison is workload-matched only: the baseline capacity mismatch
remains, the SGLang Torch/Transformers versions differ, and the engines
were run at different times. Throughput ratios are gated on fixed-budget
qualification for all three. Host tests cover flag construction, scheduler
capacity parsing, snapshot/digest/repeat guards and the three-way gate.

### Owner-run SGLang results (December 20, 2026)

SGLang runner commit `ac23587c07d7f39d61888f290151e51f497d2986`.
Archive SHA-256 `9a5147b7752805ffa12e431ff67880b170a3fb8e3bde4585f6d367d2ff3aa20a`.
The same canonical workload digest as above was verified across all three
reports; each engine completed 256 measured requests (8,192 output and
32,768 input tokens), 106 warmups, and all eight fixed-budget waves.
No early EOS, failures or prompt token mismatches.

| Concurrency | Isocline TPS | vLLM TPS | SGLang TPS | SGLang median trial TTFT p50 (ms) |
|---:|---:|---:|---:|---:|
| 1 | 140.95 | 184.75 | 199.32 | 17.69 |
| 4 | 348.29 | 585.94 | 577.71 | 47.00 |
| 16 | 527.33 | 1499.96 | 1266.84 | 128.50 |
| 32 | 475.17 | 1698.34 | 1590.69 | 249.61 |

SGLang runtime: 0.4.9.post6, Torch 2.7.1+cu126, Transformers 4.54.0,
FlashInfer 0.2.9rc2, sgl-kernel 0.2.7. Observed scheduler capacity 16,384
tokens; GPU-wide idle 72 MiB, sampled peak 2,319 MiB (135 samples), peak
power 79.94 W, startup 114.05 s (not matched cold-start conditions).
Isocline/vLLM/SGLang actual capacities or stack are still not all matched;
different run times, configuration, and thermal state limit interpretation.
These are workload-qualified measurements, not an equal-capacity ranking.
Isocline achieves 70.7% of the fastest engine at C1 but 28.0% at C32,
with its own throughput declining from C16 to C32. Its median trial
post-first-token p50 rises from ~6.46 ms at C1 to ~46.49 ms at C32.
This end-to-end observation motivates isolating attention and scheduling
costs; it is not a prediction of achievable speedup.

## Isocline-only attention ablation (GPU validation pending)

The historical benchmark disabled native paged decode and guarded prefill,
even though both are implemented. The first optimization experiment tests
existing paths, not new kernel implementations or default changes:

| Profile | Native D64 decode | Prefill |
|---|---|---|
| reference_before | off | reference |
| native_decode | on | reference |
| guarded_prefill | off | guarded SDPA |
| native_and_guarded | on | guarded SDPA |
| reference_after | off | reference |

The runner `benchmarks.run_linux_attention_ablation` reuses the original
workload and verifies model snapshot, CUDA, GPU, Torch and Transformers
versions. All other serving configuration is fixed. Each profile has a
fresh server process, identical warmup schedule, all eight trials,
GPU samples, startup logs and final scheduler metrics (capacity,
preemptions, graph counters if available). The reference bookends expose
time/order effects. Candidate speeds are relative to the pooled median of
the four reference trials per concurrency. A conservative screening flag
requires verified equal 16,384-token capacity, fixed output budget,
reference throughput drift <=10%, exact reference-to-reference and
candidate-to-reference measured **rendered text hashes**, and >10%
throughput improvement. The 10% thresholds are exploratory heuristics, not
statistical confidence intervals or release criteria. Text hashes do not
establish token-ID/logit parity. Existing kernel correctness tests are
required before running this experiment. Preloaded extension logs alone
do not prove execution; independently inspect actual kernel dispatch via
profiling if a candidate gains speed. Never adopt a profile automatically.

### Owner-run attention ablation (December 20, 2026)

Commit `72e9da4e49e66b954388af86cff91b227110ea7f`; archive SHA-256
`8c1cc274578105f7e4992bd8dea183d6269e70ee2f25e31f051e38ffba1e0959`.
All five profiles completed 256 measured requests each, 106 warmups each,
all eight fixed-budget trials each. All verified 1024 physical blocks
(16,384 token slots), zero preemptions, peak 32 running requests. All raw
reports and the summary recomputation agree with the original manifest.

| Concurrency | Pooled reference TPS | Native decode | Guarded prefill | Combined | Reference text mismatches / 64 |
|---:|---:|---:|---:|---:|---:|
| 1 | 142.25 | 143.03 | 142.83 | 144.21 | 0 |
| 4 | 327.04 | 300.07 | 304.23 | 307.39 | 4 |
| 16 | 544.55 | 555.23 | 565.11 | 552.57 | 1 |
| 32 | 488.99 | 505.57 | 514.25 | 533.32 | 4 |

No candidate met the predeclared conservative gate. Combined C32 is
9.1% above the reference median, but below the >10% screening threshold
and has text differences. At C4 reference throughput drift was 18.4%,
and at C4/C16/C32 reference-to-reference text hashes already differed.
Possible causes include changing batch composition/rounding and thermal
or clock history; the measurements do not establish causes or show that
any text variation is semantically incorrect. No new production default.

Reference-before final counters (including warmups): 3134 scheduler
iterations, 2874 graph replays, 260 fallbacks, all `prefill_or_mixed`;
9540 graph-generated rows and 11,584 generated tokens, no graph registry
misses, six graph captures. These counters do not attribute wall time.
The workload has 128-token prompts and the fixed scheduler token budget
was 256, so many prefills cannot be admitted to one batch with decode.
Test larger token budgets before writing new kernels. Reference-before
GPU temperature sampled median 63 C, reference-after median 72 C;
this reinforces the fixed-order/thermal limitation.

## Scheduler token-budget experiment (owner GPU validation pending)

Keep both attention optimizations disabled, FP16 model/KV, 1024x16
verified KV blocks, prefill chunk 128, and all other configuration fixed.
Run `benchmarks.run_linux_scheduler_budget` with the original baseline
directory and exact snapshot. Test budgets 256 (before), 512, 1024,
2048, 4096, 256 (after); cooldown defaults to 15 s between servers, not
a guarantee of equal temperatures. Use only the retained original
workload. Drained server metrics are requested after warmup and after
each measured trial, **outside** timed waves. Delta checks enforce
scheduler generated-token consistency and graph step accounting. Report
per-wave graph steps/rows, fallbacks by reason, captures, mean scheduled
tokens, padding and preemptions. The callback is opt-in and the prior
benchmark driver is unchanged when omitted. Keep the prior strict
rendered-text and capacity gate, independent of observed throughput.

An optional separate C16/C32 host diagnostic uses the original 256
budget, activates existing batch timing and graph host timing, and
writes its own subset manifest and digest. This run is excluded from
the throughput comparison; logging and instrumentation can perturb
timing. Timings split host preflight/reserve/build/forward submit,
synchronization wait, commit and stats. Sync wait does not alone equal
GPU kernel duration and host replay submission is not GPU execution time.
Use a separate GPU trace if the next experiment requires attribution.
The scheduler implementation and production defaults are unchanged.

### Owner-run scheduler budget results (December 20, 2026)

Commit `94382ede86924d725b19951560d395d71384fdcc`; archive SHA-256
`c2cb26ddb28a0e309133fd90dbfdbc28371d71a8e4073c5cb6109240d46ee053`.
All six profiles completed 256 measured requests and 106 warmups each;
separate instrumented diagnostic also completed. Same original manifest
digest for all measured profiles; all six verify 1024x16 slots, no
preemptions; raw wave counter deltas and comparison match recomputation.

| Scheduler budget | C1 TPS | C4 TPS | C16 TPS | C32 TPS | GPU sampled peak MiB |
|---:|---:|---:|---:|---:|---:|
| 256 before | 144.18 | 296.31 | 524.97 | 501.34 | 1801 |
| 512 | 141.10 | 355.63 | 726.13 | 797.38 | 1801 |
| 1024 | 143.02 | 359.80 | 775.31 | 1049.84 | 1803 |
| 2048 | 140.60 | 348.66 | 1011.47 | 1280.84 | 1751 |
| 4096 | 137.15 | 383.58 | 1053.20 | 1377.88 | 1897 |
| 256 after | 140.96 | 366.01 | 546.20 | 414.20 | 1801 |

At C32 pooled 256 reference median 492.47 TPS; experimental budget 4096
achieves 2.80x, 81.1% of historical vLLM and 86.6% of historical SGLang
rates for this workload. Historical rival stack, realized cache capacity
and batch policy still differ. C32 measured graph fallbacks fell from
17–18 per trial to 2, graph rows rose from 724–739 to 988–991 of 1024
generated tokens, and iterations fell from 48–49 to 33. C32 median
trial TTFT p50: 574.10/735.06 ms reference bookends, 234.72/249.08/268.42
ms for 1024/2048/4096 budgets. This demonstrates the throughput/TTFT
tradeoff and the importance of batch formation. Observed 4096-budget
max batch actually 3969 tokens; no assertion all batches reach 4096.

The strict candidate gate still failed: C32 reference drift 17.4%, six
reference-reference text mismatches, budget 4096 three/seven mismatches
against first/last reference, respectively. C16 references differed once;
C4 reference rate drift 23.5%. No recommendation to change defaults.
GPU temperature median ranged 63–71 C across the six runs. Fixed order
and two trials/concurrency remain limitations.

Separately instrumented 256-budget diagnostic (not throughput timing):
median host build 2.095 ms for pure 16-row shapes and 3.36 ms for pure
32-row shapes; sync wait 7.645/9.9 ms; total 10.135/14.21 ms. Mixed or
prefill-shaped batches (tokens > requests) median ForwardHost 80.63 ms,
total 83.465 ms (62 logged steps, including warmup/capture and various
shapes). These are instrumented wall times, not exclusive CUDA kernel
durations. Graph host timing accrued 115.33 ms in metadata over 148
replays. Improve quality confidence first; investigate batch construction
and actual kernel trace separately afterward.

## Fixed-history numerical diagnostic (owner GPU validation pending)

Before promoting 4096, run `benchmarks.run_linux_batch_numerics` with
the original benchmark directory, same snapshot and same client runtime.
Use the 32 real C32 prompts from saved repeat 1 (optionally repeat 2),
serial FP16 teacher trajectory (32 predictions each), then compare full
vocabulary logits at all 1024 identical-history checkpoints under:

- serial repeat (1/1),
- wide prefill / serial decode (32/1),
- serial prefill / wide decode (1/32),
- prefill groups of 2, 16 and 32 / decode groups of 32.

Capture actual logits rather than graph-captured argmax, verify cache
length/allocator cleanup, finite values and graph replay, and save per-row
max absolute error, relative RMSE, cosine, top5 overlap, top1 IDs and
reference/actual top-2 logit margins. Reference logits use ~300 MiB CPU
memory; raw logits are not persisted. Subsequent inputs are the serial
reference predictions, even if an EOS would occur, so differences do not
compound across divergent histories. Stop-token predictions are reported.
This isolates batch-geometry numerics but is **not** a full recreation of
mixed HTTP scheduler batches, a semantic quality evaluation, or an
independent correctness oracle. Different output text may reflect
numerically close alternatives; margins are diagnostics, not a waiver of
the exact-output gate. No performance timings or thresholds are imposed
here and no production defaults change. The serial repeat provides a
same-shape determinism control. After this, repeat-budget runs and
independent quality checks are needed before any production change.

### Owner-run numerical diagnostic (December 20, 2026)

Commit `a8991520d255fac768421352fc1fafc10e22f64f`.
Archive SHA-256 `9ff7a16a35282fe30cfc1150b8a40488df502edca02a35488606379bbe2f6dd3`.
All 6144 raw checkpoints match the recomputed metrics and stored teacher
token IDs. Same original workload digest, C32 repeat 1, no reference
stop-token predictions.

| Prefill/decode group | Top1 mismatches / 1024 | Maximum relative RMSE | Mean top5 overlap |
|---|---:|---:|---:|
| 1/1 serial repeat | 0 | 0 | 1.00000 |
| 32/1 | 6 | 0.006211 | 0.99805 |
| 1/32 | 3 | 0.006764 | 0.99746 |
| 2/32 | 3 | 0.005487 | 0.99746 |
| 16/32 | 4 | 0.006182 | 0.99746 |
| 32/32 | 2 | 0.005230 | 0.99766 |

Serial repeat was exactly equal on all 1024 rows. 32/32 minimum cosine
0.9999877; both mismatches had reference margins <=0.015625; maximum
mismatch reference margin across any layout was 0.03125. All differing
top1 pairs retain top5 overlap of 1 on those checkpoints. This supports
a batch-geometry numerical explanation on this workload, but does not
prove semantic parity, attribute a particular arithmetic operator, or
qualify the fast scheduler profile for release. Do not change strict
output gate or publish as an exact-output result.

## Packed batch metadata experiment (owner GPU validation pending)

The 256-budget host diagnostic showed median 3.36 ms batch build for
pure 32-row shapes. The original batch builder creates one device
read-slot tensor per request, plus separate token, position, write and
last-index tensors. `ISOCLINE_INFER_PACKED_BATCH_METADATA=1` opts in to
host-side planning from the authoritative allocated physical block
tables, packs all values once into one int64 device tensor, then uses
contiguous non-overlapping views. This removes repeated device tensor
constructions and per-position physical slot method calls (it does not
prove the count of actual DMA operations). Only exact CUDA FP16
`PagedKVCache` is eligible; compressed cache and other dtypes retain
the original implementation. No production flag or default budget
change, no changes to graph capture, allocation, cache writes or model
arithmetic. Packed-build counters enable runtime activation verification.

Tests compare randomized fragmented/shared block-table metadata against
the original per-position definition, invalid mappings, exact device
metadata, same-layout mixed/eager/graph logits and allocator cleanup.
Before HTTP timing, run `run_linux_batch_numerics --packed-metadata-parity`
at fixed 32/32 on the original prompt subset; require all 1024 full-vocab
logit rows bit-exact vs original metadata and 32 packed builds. Then
`run_linux_metadata_ablation` brackets the packed profile with two
original metadata profiles, all with 4096 token budget, equal cache
capacity, reference attention and fixed workload. Verify packed builds
equal scheduler iterations. Optional C16/C32 separate host diagnostics
compare Build timings; the instrumented trials are not throughput
measurements. The existing strict text and reference drift gate remains
in place. An independent quality oracle and repeated runs remain pending.

### Owner-run packed metadata results (December 20, 2026)

Commit `87cc7809cb08db677c9f30b13a3adf82e2e256ac`. Archive SHA-256
`b4b6527b91debae2565f778ca75f4a4e7dc13146abe55a9090bce03c4d610e9d`.
30 GPU/CPU pytest tests passed; full same-32/32 model diagnostic passed
all 1024 full-vocabulary rows bitwise, with 32 packed metadata builds.
All three throughput profiles completed 256 measured requests and 106
warmups each, verified 1024x16 blocks, no preemptions. All recomputed
wave counters and report comparison agree; packed profile 3036/3036
scheduler iterations used the new path.

| Concurrency | Reference before TPS | Packed TPS | Reference after TPS |
|---:|---:|---:|---:|
| 1 | 142.35 | 143.73 | 140.66 |
| 4 | 417.57 | 345.04 | 336.23 |
| 16 | 957.43 | 941.47 | 946.72 |
| 32 | 1009.90 | 1449.91 | 1351.76 |

C32 packed rate 1449.91 TPS, identical rendered texts vs both references
for all 64 requests, pooled reference median 1217.50 TPS. The two C32
reference medians differ by 33.9%, so even that promising gain is not
repeat-qualified. No candidate passed the strict gate. Peak GPU-wide
memory 1913/1913/1883 MiB. No new default.

Separately instrumented C32 pure-shape medians: Build 2.865 -> 0.955 ms,
ForwardHost 0.740 -> 1.480 ms, SyncWait 9.810 -> 9.825 ms, Total
13.535 -> 12.575 ms (60 logged steps each). C16 Build 1.610 -> 0.610 ms.
These are wall-time stage observations, not independent kernel durations.
Graph metadata host timing for the two diagnostic runs was ~89.69 vs
197.11 ms in total; stage timing shifts can include changed synchronization.
The next experiment removes the per-row device-copy launches from the
reused graph metadata update, rather than altering model arithmetic.

## Fused graph metadata update (GPU compilation/validation pending)

Experimental `ISOCLINE_INFER_FUSED_GRAPH_METADATA=1` requires packed
batch metadata, padded graphs, reusable metadata and the exact CUDA FP16
dense paged KV cache. On pure decode batches, the packed device buffer
also contains validated read-offset and length descriptors. The new CUDA
extension updates the existing graph-owned token IDs, positions, write
slots, last indices, padded read slots and validity mask with a single
kernel on the current stream. Dummy rows use distinct pre-reserved
scratch slots with exactly one valid read; masked real suffixes repeat
the first historical slot, matching the existing updater. Graph addresses
stay fixed. First capture, eager batches, unsupported/disabled paths,
compressed KV and allocator logic are unchanged. Extension loads at
graph manager initialization, never during graph capture. Metadata shape
and device checks and bounds guard are included; malformed internal
descriptor data is an error, not a silent fallback.

GPU tests compare exact metadata, scratch/padded rows, fixed addresses
and non-default stream behavior; same-layout graph logits must be
bitwise equal. `run_linux_batch_numerics --fused-graph-parity` requires
1024/1024 exact full-vocab rows vs packed-only 32/32, and all reuse
updates taking the fused path. Then run
`run_linux_metadata_ablation --fused-graph-ablation` at 4096 tokens with
packed-only reference bookends, fixed workload, actual activation
counters and optional separate C16/C32 timing. No default changes.
The CUDA extension has not been compiled in the host workspace.
