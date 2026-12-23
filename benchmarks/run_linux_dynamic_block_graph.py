"""Experimental fixed-teacher variable-row and variable-context executor benchmark.

Pause/resume and reorder requests deterministically, with no scheduler/HTTP claim.
Compare gathered eager, exact-real-row direct eager and bucketed direct graphs.
"""
import gc
import hashlib
import json
import math
import os
import statistics

from benchmarks.benchmark_cross_engine import digest
from benchmarks.run_linux_attention_quality import text_windows,logit_metrics,summarize
from benchmarks.run_linux_high_batch_w8a8 import timing_gate
from benchmarks.run_linux_scaling_preflight import pool_blocks,budget,KV_BYTES,MIB
from benchmarks.run_linux_ragged_block_graph import (
    PROFILES,main as ragged_main,seed_ragged,timed_decode,row_order,source_contexts)
from isocline_infer.models.block_table_decode import (
    FLAG,GRAPH_FLAG,RAGGED_FLAG,DYNAMIC_FLAG,DYNAMIC_SCRATCH_BLOCKS,DYNAMIC_EAGER_FLAG)


def active_order(b,step):
    if b not in (32,64,128,256) or step<0:
        raise ValueError("Unsupported dynamic fixture")
    counts=(b,b-1,7*b//8,3*b//4,b-3,3*b//4+1)
    return row_order(b,step)[:counts[step%len(counts)]]


def greedy_comparison(ref,arm):
    if not ref or len(ref)!=len(arm):
        raise ValueError("Incomplete dynamic traces")
    mismatches=[]
    n=0
    for step,(a,b) in enumerate(zip(ref,arm)):
        order=a["order"]
        if (order!=b["order"] or len(set(order))!=len(order)
                or len(a["tokens"])!=len(order) or len(b["tokens"])!=len(order)):
            raise ValueError("Incomparable active request traces")
        n+=len(order)
        for row,x,y in zip(order,a["tokens"],b["tokens"]):
            if x!=y:
                mismatches.append(dict(step=step,row=row,reference=x,candidate=y))
    return dict(rows=n,mismatches=len(mismatches),details=mismatches)


def graph_proof(stats,b,c,steps):
    counts=[b]+[len(active_order(b,i)) for i in range(1,steps+1)]
    return (stats.get("dynamic_block_graph_enabled") is True
            and stats.get("captures")==2 and stats.get("replays")==len(counts)
            and stats.get("greedy_replays")==steps
            and stats.get("block_table_graph_replays")==len(counts)
            and stats.get("block_table_graph_updates")==len(counts)-2
            and stats.get("padding_rows")==sum(b-n for n in counts)
            and stats.get("real_rows")==sum(counts)
            and stats.get("padded_replays")==sum(n!=b for n in counts)
            and stats.get("dynamic_scratch_rows")==DYNAMIC_SCRATCH_BLOCKS
            and stats.get("scratch_slots")==DYNAMIC_SCRATCH_BLOCKS*16
            and set(stats.get("keys",[]))=={f"{b}x{c}:dynamic:block",f"{b}x{c}:greedy:dynamic:block"})


def memory_budget(b,c,free,graph):
    mem=budget(b,c,free,graph=False)
    if graph:
        mem["estimated_pool_peak_mib"]=2*mem["pool_mib"]+DYNAMIC_SCRATCH_BLOCKS*16*KV_BYTES/MIB
        mem["headroom_mib"]+=512
    mem["admitted"]=mem["estimated_pool_peak_mib"]+mem["headroom_mib"]<=mem["free_before_mib"]
    return mem


def logit_fingerprint(logits,order):
    if logits.ndim!=2 or logits.shape[0]!=len(order):
        raise ValueError("Unexpected full-logit shape")
    host=logits.detach().cpu().contiguous()
    return dict(order=list(order),shape=list(host.shape),dtype=str(host.dtype),
                sha256=hashlib.sha256(host.numpy().tobytes()).hexdigest(),
                tokens=host.argmax(-1).tolist())


def matched_eager_proof(stats,b,steps):
    counts=[len(active_order(b,s)) for s in range(steps+1)]
    return (stats.get("dynamic_eager_fallback_enabled") is True
            and stats.get("dynamic_eager_fallbacks")==len(counts)
            and stats.get("dynamic_eager_real_rows")==sum(counts)
            and stats.get("dynamic_eager_padding_rows")==sum(b-n for n in counts)
            and stats.get("captures")==0 and stats.get("replays")==0
            and stats.get("registry_size")==0
            and stats.get("fallback_reasons",{}).get("registry_full")==len(counts))


def full_graph_proof(stats,b,c,steps):
    counts=[len(active_order(b,s)) for s in range(steps+1)]
    return (stats.get("captures")==1 and stats.get("replays")==len(counts)
            and stats.get("greedy_replays")==0
            and stats.get("block_table_graph_replays")==len(counts)
            and stats.get("block_table_graph_updates")==len(counts)-1
            and stats.get("padding_rows")==sum(b-n for n in counts)
            and stats.get("real_rows")==sum(counts)
            and set(stats.get("keys",[]))=={f"{b}x{c}:dynamic:block"})


def run_arm(torch,model,rows,b,c,a,profile,contexts,*,full_diagnostic=False):
    from isocline_infer.engine.batch import BatchItem
    from isocline_infer.engine.batch_executor import BatchedModelExecutor
    from benchmarks.run_linux_g32_mlp_model import release
    from benchmarks.run_gpu_roofline import gpu_snapshot
    from isocline_infer.models import w8a8_model,chunked_decode
    direct=profile!="reference"
    graph=profile=="direct_graph"
    matched=profile=="matched_eager"
    registry=graph or matched
    if profile not in (*PROFILES,"matched_eager") or (full_diagnostic and not registry):
        raise ValueError("Unsupported dynamic arm")
    os.environ.update({FLAG:str(int(direct)),GRAPH_FLAG:str(int(registry)),
        RAGGED_FLAG:"1",DYNAMIC_FLAG:"1",DYNAMIC_EAGER_FLAG:str(int(matched)),
        "ISOCLINE_INFER_BATCHED_GRAPH":str(int(registry)),
        "ISOCLINE_INFER_HIGH_CONCURRENCY_GRAPH":str(int(registry)),
        "ISOCLINE_INFER_MAX_DECODE_GRAPHS":"0" if matched else "4"})
    torch.cuda.empty_cache()
    free,_=torch.cuda.mem_get_info()
    mem=memory_budget(b,c,free,registry)
    result=dict(profile=profile,direct=direct,graph=graph,matched_eager=matched,full_diagnostic=full_diagnostic,source_contexts=contexts,
                memory_budget=mem,gpu_before=gpu_snapshot())
    if not mem["admitted"]:
        result["status"]="skipped_memory_budget"
        return result,None
    ex=None
    histories=[x-a.warmup-a.steps-1 for x in contexts]
    if min(histories)<2:
        raise ValueError("Too little prefix history")
    try:
        torch.cuda.reset_peak_memory_stats()
        w8a8_model.reset_stats();chunked_decode.reset_stats()
        ex=BatchedModelExecutor(model,num_blocks=pool_blocks(b,c),block_size=16)
        if ex.block_table_decode!=direct or bool(ex.decode_graphs)!=registry:
            raise RuntimeError("Unexpected dynamic eligibility")
        if registry and not ex.decode_graphs.dynamic_block_graph:
            raise RuntimeError("Dynamic graph unavailable")
        states=seed_ragged(torch,ex,rows,b,histories)
        if ex.block_table_builds or (registry and ex.decode_graphs.stats()["captures"]):
            raise RuntimeError("Decode path activated during prefill")
        expected_lengths=[histories[i%len(rows)] for i in range(b)]

        def inputs(order):
            return [BatchItem(states[i],[rows[i%len(rows)][expected_lengths[i]]],
                              is_decode=True) for i in order]

        def advance(order):
            for i in order:
                expected_lengths[i]+=1
            if any(s.length!=expected_lengths[i] for i,s in enumerate(states)):
                raise RuntimeError("Paused or active request committed incorrect length")
            if any(p<0 or p>=ex.cache.num_blocks for s in states for p in s.block_table):
                raise RuntimeError("Request obtained a non-allocator block")

        order=active_order(b,0)
        logits=ex.execute_batch(inputs(order),greedy=False)
        advance(order)
        if logits.shape!=(b,model.config.vocab_size) or not bool(torch.isfinite(logits).all()):
            raise RuntimeError("Invalid dynamic full-logit probe")
        fingerprints=[logit_fingerprint(logits,order)] if full_diagnostic else []
        probe=logits.detach().cpu() if not full_diagnostic else None
        del logits
        times,greedy,timed_rows=[],[],0
        for step in range(1,a.warmup+a.steps+1):
            order=active_order(b,step)
            if full_diagnostic:
                out=ex.execute_batch(inputs(order),greedy=False)
                advance(order)
                if not bool(torch.isfinite(out).all()):
                    raise RuntimeError("Nonfinite dynamic logits")
                f=logit_fingerprint(out,order)
                fingerprints.append(f)
                greedy.append(dict(order=order,tokens=f["tokens"]))
            else:
                out,elapsed=timed_decode(torch,ex,inputs(order))
                advance(order)
                if out.shape!=(len(order),) or not math.isfinite(elapsed) or elapsed<=0:
                    raise RuntimeError("Invalid dynamic greedy output")
                greedy.append(dict(order=order,tokens=out.detach().cpu().tolist()))
                if step>a.warmup:
                    times.append(elapsed*1000)
                    timed_rows+=len(order)
            del out
        expected=1+a.warmup+a.steps
        if ex.block_table_builds!=(expected if direct else 0) or w8a8_model.stats():
            raise RuntimeError("Unexpected direct or W8A8 execution costs")
        gs=ex.decode_graphs.stats() if registry else None
        if graph and not (full_graph_proof if full_diagnostic else graph_proof)(gs,b,c,a.warmup+a.steps):
            raise RuntimeError(f"Unexpected dynamic graph proof: {gs}")
        if matched and not matched_eager_proof(gs,b,a.warmup+a.steps):
            raise RuntimeError(f"Unexpected padded eager proof: {gs}")
        result.update(status="ok",greedy=greedy,graph_stats=gs,
                      block_table_builds=ex.block_table_builds,
                      metadata=ex.memory_stats()["packed_batch_metadata"],
                      peak_allocated_mib=torch.cuda.max_memory_allocated()/MIB,
                      peak_reserved_mib=torch.cuda.max_memory_reserved()/MIB,gpu_after=gpu_snapshot())
        if full_diagnostic:
            result["fingerprints"]=fingerprints
        else:
            result.update(executor_output_tps=timed_rows*1000/sum(times),timed_real_rows=timed_rows,
                          median_ms=statistics.median(times),samples_ms=times)
        return result,probe
    finally:
        if ex is not None:
            release(ex,list(ex.cache.requests.values()))
            del ex
        gc.collect();torch.cuda.empty_cache()


def run_case(torch,model,tok,b,c,a,report,persist):
    rows=text_windows(tok,c+1,a.sources)
    contexts=source_contexts(c,a.sources)
    labels=torch.tensor([rows[i%a.sources][contexts[i%a.sources]-a.warmup-a.steps]
                         for i in range(b)],dtype=torch.long)
    report.update(batch=b,context=c,source_contexts=contexts,prompt_sha256=digest(rows),
                  active_counts=[len(active_order(b,s)) for s in range(1+a.warmup+a.steps)],
                  sweeps=[],qualification={})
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
            print("DYNAMIC_TIMING",b,c,p,arm["executor_output_tps"],flush=True)
        for p,ref in (("direct_eager","reference"),("direct_graph","reference"),
                      ("direct_graph","direct_eager")):
            arm=sweep["arms"][p]
            q=dict(probe=summarize([logit_metrics(torch,probes[ref],probes[p],labels)]),
                   greedy=greedy_comparison(sweep["arms"][ref]["greedy"],arm["greedy"]))
            arm["vs_"+ref]=q
            print("DYNAMIC_QUALITY",b,c,p,ref,q["probe"]["diagnostic_gate"],
                  q["probe"]["bitwise_exact"],q["greedy"]["mismatches"],flush=True)
        del probes;persist()
    arms=[s["arms"] for s in report["sweeps"]]
    graph_vs_eager=timing_gate([dict(reference=s["direct_eager"],direct_graph=s["direct_graph"])
                               for s in arms],"direct_graph",profiles=("reference","direct_graph"))
    for p in PROFILES[1:]:
        q=timing_gate(arms,p,profiles=PROFILES)
        parity=all(s[p]["vs_reference"]["probe"]["diagnostic_gate"]
                   and s[p]["vs_reference"]["greedy"]["mismatches"]==0 for s in arms)
        exact=(p!="direct_graph" or all(s[p]["vs_direct_eager"]["probe"]["bitwise_exact"]
                   and s[p]["vs_direct_eager"]["greedy"]["mismatches"]==0 for s in arms))
        q.update(reference_parity=parity,direct_graph_parity=exact,
                 experiment_qualified=parity and exact and q["speed_qualified"],
                 production_qualified=False)
        if p=="direct_graph":
            q["vs_direct_eager_timing"]=graph_vs_eager
            q["incremental_graph_speed_qualified"]=graph_vs_eager["speed_qualified"] and exact
        report["qualification"][p]=q
    print("DYNAMIC_CASE",b,c,json.dumps(report["qualification"]),flush=True)
    persist()


def main():
    ragged_main(case_runner=run_case,scope=__doc__,report_name="dynamic_block_graph.json",
                extra_settings={DYNAMIC_FLAG:"1"},min_batch=32,
                default_cases=["32:256","64:256","128:256","256:256","128:512"])


if __name__=="__main__":
    main()
