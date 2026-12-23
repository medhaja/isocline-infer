# High-concurrency HTTP throughput and quality strategy

The owner RTX 3060 Laptop (SM86, 6 GiB, 80 W reported Linux limit) has
already produced 3480.69 output tokens/s in the experimental internal
continuous-batching scheduler. This is not an HTTP serving result.
Complete-coverage FP16 is reproducible but differs from the previous
policy on two C64 and one C128 request histories; do not promote it.

The historical HTTP comparison used prompt128/output32 at C32:
vLLM 0.9.1 approximately 1698 and SGLang 0.4.9.post6 approximately
1591 aggregate output TPS (two-trial medians). The best later Isocline
HTTP two-trial median on that workload was approximately 1872.
These were separate experiments, with actual KV capacity and thermal
differences. No 2x or 10x comparative speed claim follows from the
internal scheduler or fixed-history raw decode rates.

## Measure the actual HTTP stack before more kernel work

New opt-in driver `benchmarks.run_linux_high_concurrency_http`.

- Same local Qwen2.5-0.5B-Instruct snapshot, FP16 weights and KV, greedy
  streaming chat API on loopback, deterministic prompts, exact usage
  accounting, separate warmup and measured requests. Record actual
  output budgets and finish reasons. Existing API cannot suppress EOS;
  early stop remains an unqualified fixed-budget case.
- C32/64/128/256, 256 measured requests per wave, two repeats by default.
  Request ceiling set to the highest offered concurrency in each
  engine. Prefix cache disabled. Requested 2048 token scheduler budget;
  Isocline per-request chunk128, vLLM/SGLang chunk schedules differ.
  A C256, p128, cap32 case sizes ordinary storage to 2816 blocks,
  45056 token slots, approximately 528 MiB FP16 KV including one
  extra physical block per admitted sequence. Scratch is separate.
- Check GPU free memory in a disposable CUDA child. The Isocline
  conservative startup estimate covers two pool copies, scratch,
  1200 MiB model and 1536 MiB workspace/headroom; it is not a guarantee.
  If admission fails, explicitly choose a smaller workload, never
  reduce concurrency in a reported comparison.
- Both Isocline benchmark profiles use optimized mixed/native prefill,
  shared/fused prefill RoPE and dynamic direct decode. The sole ablation
  is the normal versus complete-coverage graph policy including its
  graph quota (6 versus 9 at C256). Do not enable unvalidated exact
  fallback or fused decode RoPE here. No production default changes.
- vLLM and SGLang use prior pinned versions and same capacity requests;
  verify actual capacity after startup. A requested value is not proof
  of realized capacity (historically vLLM ignored its block override).
  Compare pairs at identical workload and retain capacity mismatch
  explicitly; timings alone do not qualify release quality.
- Record per-request TTFT/TPOT/latency and aggregate generated TPS,
  GPU-wide sampled memory/power/temperature/clocks, actual Isocline
  peak admitted concurrency, graph rows/replays/captures/fallbacks,
  mean scheduled requests/tokens, native prefill token fraction,
  preemptions and allocator cleanup. HTTP text-hash parity is rendered
  text evidence, not exact token-ID or full-logit equivalence.
- Engine launch/capture/OOM failures are retained. Continue other
  engines at the same settings; no comparisons involving a failed
  engine. Pairwise fixed-budget checks are independent of a third
  engine's early EOS. Single sweep is exploratory. Repeat with two
  sweeps before claiming stable advantage (reverse engine order).
- Detect availability of torch.backends.cuda.matmul.allow_fp16_accumulation
  in a disposable child; do not enable it for this comparison.

Host tests check all geometry/flags, capacity and budget qualification,
actual activation counters, rendered text accounting and stable pair
ordering. The owner GPU/HTTP run is still required.

## Next quality policy

Keep bitwise/logit/token equality for truly semantics-preserving changes
(metadata, scratch, cache ownership, layout-only refactors when arithmetic
is unchanged). For arithmetic-changing candidates use same-history
held-out true-next-token NLL, KL, top-k/margin and task quality, with
thresholds fixed before measured comparisons. Sample multiple lengths
and batches and at least thousands of tokens; record uncertainty and
nonfinite values. Evaluate real prompts separately from synthetic HTTP
traffic. Do not suppress or reinterpret prior exactness failures. Do not
claim a quality pass without an independent held-out evaluation.

After measuring end-to-end: prioritize high-throughput W8A8 prefill with
FP16 decode/down-projection controls; separate prefix-reuse workload;
bounded CPU/GPU overlap with correct cache lifetimes; mixed prefill
graph partitioning. Fast FP16 accumulation is a separate numerical
experiment only if the installed PyTorch exposes it. Quantized KV
requires its own quality/latency/memory checks. Avoid assuming theoretical
Tensor Core ratios are end-to-end speedups. Existing 80 W limit is
recorded; no overclocking or firmware/power changes are attempted.
