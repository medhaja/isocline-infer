# Dynamic graphs under actual continuous batching

A model-level pure-decode executor benchmark cannot establish serving
throughput. The current scheduler plans decode first, then prefill until
the token/KV budget is exhausted. Mixing the two work types makes the
direct block-table graph ineligible. This experiment measures whether
bounded decode-only scheduling is beneficial.

The optional ISOCLINE_INFER_EXPERIMENTAL_DECODE_ISOLATION=1 policy is
off by default. It applies only to the existing opt-in dynamic direct
graph and greedy execution. After normal side-effect-free planning,
if a mixed plan contains a valid dynamic row/context bucket and its
graph is cached or can be admitted, retain the decode subset only.
No allocator, sampling, admission, or request history changes.
The policy never defers an already pure batch, invalid geometry, or
a graph whose registry is full without that key. At most two planned
mixed steps can be isolated before a real prefill step must reset
the credit. Natural all-decode steps do not reset it. This bounds the
additional number of deliberately deferred plans, not elapsed time;
the existing decode-first scheduler can still delay prefill under
token/KV pressure. A graph capture can also be expensive.

The benchmark uses the real ContinuousBatchingScheduler, BatchedModelExecutor,
request and physical allocator. Submit a fixed queued burst of 150% of
capacity, varied real prompt lengths and 48/64/80/96-token greedy
generation budgets; EOS ignored for exact output accounting. Prefix reuse
disabled, no synthetic KV histories, no teacher-forced tokens. Requests
finish and are replaced naturally. No timed network, tokenization or
server overhead. All profiles share identical request manifests, capacity,
token budget (max(512,8*capacity)), chunk size 128, KV pool and six graph
slots. Compare gathered graph/eager dispatch, dynamic direct graphs with
normal scheduling, and dynamic direct graphs with decode isolation. The
reference uses existing gathered graph eligibility; not gathered eager only.
Each profile first completes an identical warm wave using the same cache
and graph addresses, then a timed wave, in two reversed profile orders.

Measure output TPS including real prefill and scheduler work, TTFT,
TPOT and inter-token gaps, prefill/mixed/decode step mix, graph row coverage,
captures, fallbacks, isolation counters and peak GPU memory. Verify exact
output budgets, computed work, no preemptions, allocator cleanup, and
reconciliation of every scheduler iteration with graph counters.
Compare free-running output sequences exactly, including first divergent
position per request. Differences are not assumed harmless. Qualification
requires repeated stable >5% TPS gain, no output differences, warm vs
measured parity, and p95 TTFT/TPOT no more than 15% worse. These are
experimental gates only; no cross-engine or HTTP claim. Report failed
quality/latency gates independently of speed. Conservative admission
may skip larger cases on 6 GB. No production defaults changed.

Host tests cover policy, registry saturation, credit, workload accounting
and graph counters; the real scheduler integration with a CPU fake
executor tests progress and no dropped tokens. Owner GPU run pending.
