# Extended native prefill and scheduler budget ablation

Owner result af9a114, 39 tests passed. Two reversed trials, actual scheduler
output TPS (not HTTP or teacher-forced decode executor TPS):

| Batch/context | Previous mixed | Native mixed prefill |
|---|---|---|
| 32/256 | 1101.0 / 1157.3 | 1252.7 / 1289.2 |
| 64/256 | 1486.4 / 1690.5 | 1906.3 / 1828.5 |
| 128/512 | 1550.9 / 1642.9 | 1951.6 / 1969.3 |

All three had identical schedules and repeat output parity within arms,
but cross-arm exact generation failed (1/48, 2/96, 16/192 request sequences
differed). C32 and C128 cleared the repeat timing gate; C64 did not.
No production qualification. C128 first sweep mixed time 7.190 -> 5.257s;
59,585 of 66,712 prompt tokens were handled by the direct kernel (remaining
pure prefill or mixed with too few decode rows). The native path was
constrained to mixed batches with >=16 direct decode rows and <=128
query tokens per segment.

New opt-in ISOCLINE_INFER_EXPERIMENTAL_EXTENDED_PREFILL=1 plus all prior
trusted model/cache/packing and native mixed prefill flags extends
coverage to explicit pure prefill and mixed batches even if the decode
prefix cannot use native block-table GQA. In the latter case the decode
prefix retains the pre-existing reference attention, in original order.
Extend query chunks to <=512 and total suffix <=4096 with identical causal
tiles and per-request table metadata; the context bound stays 512.
Unflagged old mixed prefill still has the original 128/2048 bounds.
Pure decode and all-single-token prefill-only batches do not enter the
extended kernel. No scheduler or model defaults change.

Use --prefill-budget-ablation for 64:256 and 128:512. Five arms:
* mixed_prefill: current baseline, original budget and chunk128.
* prefill_extended: only extend attention eligibility.
* prefill_budget2x: extend eligibility, twice the token budget, chunk128.
* prefill_budget2x_chunk256: same budget, double chunk size.
* prefill_budget4x_chunk512: exploratory combined larger budget/chunk.

All use identical prompt/output budgets and no prefix sharing, zero
preemptions, reverse arm order and warm full wave prior to measuring.
The last arm may be skipped on 6GB under conservative memory admission;
complete all other admitted arms even in that case. Never extrapolate
skips. Deliberately different schedules are recorded, not treated as
same-shape arithmetic comparisons. Exact multi-step generation and
latency/stability gates still apply; no quality waiver. Report output TPS,
prompt TPS, combined model-input-token TPS (different metric), native
prefill coverage, TTFT/TPOT, peak allocated/reserved memory.

Host tests validate explicit prefixes, 4096-token limits, deterministic
budget configurations; GPU tests validate cold/small/native-mixed
prefix integration, long historical chunks, unchanged decode outputs,
KV writes and bounded error. Owner GPU results pending.
