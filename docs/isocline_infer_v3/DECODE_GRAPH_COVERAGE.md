# V3 experimental pure-decode graph coverage

## Evidence from prefill RoPE ablation

On SM86 Qwen2.5-0.5B FP16, two measured C64/context256 sweeps
gave 2843.00 and 2796.98 generated tokens/s with fused prefill RoPE;
reference results were 2659.11 and 2724.38 respectively. C128/context512
fused results were 2244.74 and 2235.66 versus 2186.29 and 2142.86.
Exact natural sequence parity held against the matched experimental
reference. The repeat 5% speed gate did not pass. These are internal
continuous-batch output rates, not HTTP or cross-engine comparisons.

C64 fused first sweep: 149 pure decode steps, 114 graph replays and
35 fallback steps (557 rows, 665.64 ms executor time). The 35 fallbacks
include 20- and 12-row batches repeatedly. C128 first sweep also had
42 pure fallback steps (1396 rows, approximately 805 ms).
An important remaining cost is the shape policy and capture registry.

## Experiment

Keep the prefill schedule and fused RoPE identical across arms:

| Arm | Row buckets | Maximum row inflation | Registry cap |
| --- | --- | --- | --- |
| coverage_reference | 16,32,64,128,256 | 1.5x | 6 |
| coverage_relaxed | 16,32,64,128,256 | 2x | 6 |
| coverage_complete | 1,2,4,8,16,32,64,128,256 | 2x | 8 |

The existing dynamic flag and ragged flag are both required. The new
ISOCLINE_INFER_EXPERIMENTAL_GRAPH_COVERAGE setting is off by default.
The complete arm is restricted to trusted pure-decode metadata; mixed
planning retains the existing minimum number of rows. Existing context
and physical scratch bounds are retained. A single 128-row dummy scratch
pool suffices because the largest allowed bucket is 256 and the next
power-of-two ceiling needs at most 127 additional rows. The graph cap is
increased only in the complete experimental benchmark arm. Real rows
must be returned without dummy outputs or writes to unrelated slots.

Run --decode-coverage-ablation with 64:256 and 128:512. Every arm uses
2048 scheduled tokens, chunk512 at C64 and chunk128 at C128.
Measure forward and reverse sweeps after a full same-registry warmup.
Report pure-decode graph step and row fractions separately from
all-decode coverage, fallback time, peak memory, natural token parity,
exact scheduling, latency and repeat throughput. Full pure-decode
coverage is a diagnostic target, not assumed, because other constraints
may still prevent capture. Changed GEMM row shapes may affect numerical
parity; no arm is qualified without exact measured sequence agreement
against the matched reference and the existing timing/latency gates.
No production or end-to-end comparison claim is made.

Host policy tests enumerate every row count through 256. The SM86
GPU test captures and replays eight row buckets with distinct physical
slots, validates exact same-shape output, real KV contents, scratch
isolation and capture/update counters. Owner GPU validation pending.
