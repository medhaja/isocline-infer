"""Warm all dynamic shapes, compare bucket-matched eager and graph execution.

A full untimed teacher trace primes variable-row specializations. Reversed
timing sweeps compare gathered eager, exact-row direct eager, matched-bucket
eager (registry capacity zero), and dynamic graphs. A separate full-logit
trace fingerprints every real row at every step, not just the first probe.
"""
import json

from benchmarks.benchmark_cross_engine import digest
from benchmarks.run_linux_attention_quality import text_windows,logit_metrics,summarize
from benchmarks.run_linux_high_batch_w8a8 import timing_gate
from benchmarks.run_linux_ragged_block_graph import main as ragged_main,source_contexts
from benchmarks.run_linux_dynamic_block_graph import active_order,greedy_comparison,run_arm
from isocline_infer.models.block_table_decode import DYNAMIC_FLAG,DYNAMIC_EAGER_FLAG

PROFILES=("reference","direct_eager","matched_eager","direct_graph")
PAIRS=(("direct_eager","reference"),("matched_eager","reference"),
       ("direct_graph","reference"),("matched_eager","direct_eager"),
       ("direct_graph","direct_eager"),("direct_graph","matched_eager"))


def full_parity(ref,cand):
    if not ref or len(ref)!=len(cand):
        raise ValueError("Incomplete full-logit traces")
    rows=0
    differences=[]
    for step,(a,b) in enumerate(zip(ref,cand)):
        if any(a[k]!=b[k] for k in ("order","shape","dtype")):
            raise ValueError("Incomparable full-logit traces")
        if (len(a["shape"])!=2 or a["shape"][0]!=len(a["order"])
                or any(len(x["tokens"])!=len(x["order"]) for x in (a,b))
                or any(len(x["sha256"])!=64 for x in (a,b))):
            raise ValueError("Invalid full-logit fingerprint")
        rows+=len(a["order"])
        if a["sha256"]!=b["sha256"] or a["tokens"]!=b["tokens"]:
            differences.append(step)
    return dict(bitwise_exact=not differences,steps=len(ref),rows=rows,
                mismatch_steps=differences,
                greedy=greedy_comparison(ref,cand))


def pair_timing(sweeps,candidate,reference):
    return timing_gate([dict(reference=s[reference],candidate=s[candidate]) for s in sweeps],
                       "candidate",profiles=("reference","candidate"))


def run_case(torch,model,tok,b,c,a,report,persist):
    rows=text_windows(tok,c+1,a.sources)
    contexts=source_contexts(c,a.sources)
    labels=torch.tensor([rows[i%a.sources][contexts[i%a.sources]-a.warmup-a.steps]
                         for i in range(b)],dtype=torch.long)
    report.update(batch=b,context=c,source_contexts=contexts,prompt_sha256=digest(rows),
                  active_counts=[len(active_order(b,s)) for s in range(1+a.warmup+a.steps)],
                  sweeps=[],qualification={})
    # Discard the complete initial trace from timing qualification. It invokes
    # every real-row shape (also the full bucket), with genuine KV and all
    # layer GEMMs. Measured arms recreate independent histories afterwards.
    print("PRIMING_EXACT_SHAPES",b,c,flush=True)
    warm,probe=run_arm(torch,model,rows,b,c,a,"direct_eager",contexts)
    del probe
    report["priming"]=warm;persist()
    if warm["status"]!="ok":
        return
    for order in (PROFILES,tuple(reversed(PROFILES))):
        sweep=dict(order=list(order),arms={})
        report["sweeps"].append(sweep);persist()
        probes={}
        for p in order:
            arm,probe=run_arm(torch,model,rows,b,c,a,p,contexts)
            sweep["arms"][p]=arm;persist()
            if arm["status"]!="ok":
                return
            probes[p]=probe
            print("MATCHED_TIMING",b,c,p,arm["executor_output_tps"],flush=True)
        for p,ref in PAIRS:
            arm=sweep["arms"][p]
            q=dict(probe=summarize([logit_metrics(torch,probes[ref],probes[p],labels)]),
                   greedy=greedy_comparison(sweep["arms"][ref]["greedy"],arm["greedy"]))
            arm["vs_"+ref]=q
            print("MATCHED_QUALITY",b,c,p,ref,q["probe"]["diagnostic_gate"],
                  q["probe"]["bitwise_exact"],q["greedy"]["mismatches"],flush=True)
        del probes;persist()
    report["full_diagnostic"]={}
    for p in ("matched_eager","direct_graph"):
        arm,_=run_arm(torch,model,rows,b,c,a,p,contexts,full_diagnostic=True)
        report["full_diagnostic"][p]=arm;persist()
        if arm["status"]!="ok":
            return
    d=report["full_diagnostic"]
    parity=full_parity(d["matched_eager"]["fingerprints"],d["direct_graph"]["fingerprints"])
    arms=[s["arms"] for s in report["sweeps"]]
    consistent=all(greedy_comparison(d[p]["greedy"],s[p]["greedy"])["mismatches"]==0
                   for p in ("matched_eager","direct_graph") for s in arms)
    parity["full_vs_greedy_consistent"]=consistent
    print("MATCHED_FULL_PARITY",b,c,json.dumps(parity),flush=True)
    report["full_diagnostic"]["parity"]=parity
    for p in PROFILES[1:]:
        q=timing_gate(arms,p,profiles=PROFILES)
        reference_parity=all(s[p]["vs_reference"]["probe"]["diagnostic_gate"]
                             and s[p]["vs_reference"]["greedy"]["mismatches"]==0 for s in arms)
        exact_row_parity=(p=="direct_eager" or all(
            s[p]["vs_direct_eager"]["probe"]["bitwise_exact"]
            and s[p]["vs_direct_eager"]["greedy"]["mismatches"]==0 for s in arms))
        matched_parity=(p!="direct_graph" or (
            parity["bitwise_exact"] and consistent and all(
                s[p]["vs_matched_eager"]["probe"]["bitwise_exact"]
                and s[p]["vs_matched_eager"]["greedy"]["mismatches"]==0 for s in arms)))
        q.update(reference_parity=reference_parity,exact_row_parity=exact_row_parity,
                 matched_shape_parity=matched_parity,
                 experiment_qualified=reference_parity and exact_row_parity and matched_parity
                      and q["speed_qualified"],production_qualified=False)
        if p=="direct_graph":
            q["vs_direct_eager_timing"]=pair_timing(arms,p,"direct_eager")
            q["vs_matched_eager_timing"]=pair_timing(arms,p,"matched_eager")
            q["graph_reuse_speed_qualified"]=matched_parity and q["vs_matched_eager_timing"]["speed_qualified"]
        report["qualification"][p]=q
    print("MATCHED_CASE",b,c,json.dumps(report["qualification"]),flush=True)
    persist()


def main():
    ragged_main(case_runner=run_case,scope=__doc__,report_name="dynamic_graph_parity.json",
                extra_settings={DYNAMIC_FLAG:"1",DYNAMIC_EAGER_FLAG:"1"},min_batch=32,
                default_cases=["32:256","64:256","128:256","256:256","128:512"])


if __name__=="__main__":
    main()
