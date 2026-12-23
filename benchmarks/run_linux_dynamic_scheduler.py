"""Actual continuous batching: mixed scheduling vs bounded decode isolation.

Fixed queued burst of independent requests; real prefill/decode, natural
greedy outputs, allocator turnover. No HTTP or competitor throughput claim.
"""
import argparse
from collections import Counter
import gc
import json
import math
import os
from pathlib import Path
import subprocess
import time
from types import SimpleNamespace

from benchmarks.benchmark_cross_engine import digest,save,quantile
from benchmarks.run_linux_attention_quality import text_windows
from benchmarks.run_linux_fp16_comparison import ROOT,configure_linux_threading
from benchmarks.run_linux_high_batch_w8a8 import timing_gate
from benchmarks.run_linux_scaling_preflight import pool_blocks,MIB
from benchmarks.run_linux_dynamic_block_graph import memory_budget
from isocline_infer.engine.decode_isolation import FLAG as ISOLATE,MAX_DEFERRALS
from isocline_infer.models.block_table_decode import (
    FLAG,GRAPH_FLAG,RAGGED_FLAG,DYNAMIC_FLAG,DYNAMIC_EAGER_FLAG,MIXED_FLAG,COVERAGE_FLAG)

from isocline_infer.models.mixed_prefill import FLAG as PREFILL_FLAG,EXTENDED_FLAG
from isocline_infer.models.prefill_rope import FLAG as ROPE_FLAG,DECODE_FLAG as DECODE_ROPE_FLAG
from isocline_infer.models.exact_fallback_graph import FLAG as EXACT_FLAG

PROFILES=("reference","dynamic","isolated")
MIXED_PROFILES=("dynamic","isolated","mixed","mixed_isolated")
PREFILL_PROFILES=("mixed","mixed_prefill")
BUDGET_PROFILES=("mixed_prefill","prefill_extended","prefill_budget2x",
                 "prefill_budget2x_chunk256","prefill_budget4x_chunk512")
ROPE_PROFILES=("rope_reference","rope_shared","rope_fused")
COVERAGE_PROFILES=("coverage_reference","coverage_relaxed","coverage_complete")
SHAPE_PROFILES=("shape_reference","shape_exact","shape_exact_rope","shape_complete","shape_complete_rope")
GRAPH_CAP=6


def profile_settings(b,profile):
    if profile in (*ROPE_PROFILES,*COVERAGE_PROFILES,*SHAPE_PROFILES):
        return 2048,512 if b<=64 else 128,True
    base=max(512,b*8)
    factor,chunk={
        "prefill_extended":(1,128),"prefill_budget2x":(2,128),
        "prefill_budget2x_chunk256":(2,256),"prefill_budget4x_chunk512":(4,512)
    }.get(profile,(1,128))
    # Keep the native suffix limit and transient FP16 activation budget.
    return min(4096,base*factor),chunk,profile in BUDGET_PROFILES[1:]



def parse_cases(values):
    cases=tuple(tuple(map(int,v.split(":"))) for v in values)
    if not cases or len(set(cases))!=len(cases) or any(
            len(x)!=2 or x[0] not in (32,64,128,256) or x[1] not in (256,512) for x in cases):
        raise ValueError("Unique 32/64/128/256:256/512 cases required")
    return cases


def workload(rows,b,c):
    if b not in (32,64,128,256) or c not in (256,512) or len(rows)!=12:
        raise ValueError("Invalid scheduler fixture")
    # 150% of capacity, all queued before the first scheduler step.
    # Unequal prompts/caps drive natural completion and replacement.
    work=[]
    for i in range(b+b//2):
        cap=(48,64,80,96)[i%4]
        length=c//2+(i*17)%(c-cap-c//2+1)
        offset=(i//12)%16
        prompt=list(rows[i%12][offset:offset+length])
        if len(prompt)!=length or len(prompt)+cap-1>c:
            raise ValueError("Invalid context bound")
        work.append(dict(id=f"r{i:04d}",prompt=prompt,cap=cap))
    return work


def graph_delta(before,after,trace):
    fields=("captures","replays","fallbacks","block_table_graph_replays",
            "dynamic_eager_fallbacks","real_rows","padding_rows","dynamic_eager_real_rows")
    out={k:after[k]-before[k] for k in fields}
    if (any(v<0 for v in out.values()) or out["replays"]+out["fallbacks"]!=len(trace)
            or out["replays"]!=sum(t["graph"] for t in trace)
            or out["block_table_graph_replays"]!=sum(t["block_graph"] for t in trace)
            or out["dynamic_eager_fallbacks"]!=sum(t["padded_eager"] for t in trace)):
        raise RuntimeError("Executor/graph counters disagree")
    out["direct_graph_decode_rows"]=sum(t["decode_rows"] for t in trace if t["block_graph"])
    if any(t["block_graph"] and t["kind"]!="decode" for t in trace):
        raise RuntimeError("Direct graph executed mixed/prefill batch")
    out["fallback_reasons"]={k:v-before["fallback_reasons"].get(k,0)
         for k,v in after["fallback_reasons"].items()
         if v!=before["fallback_reasons"].get(k,0)}
    if sum(out["fallback_reasons"].values())!=out["fallbacks"]:
        raise RuntimeError("Fallback accounting mismatch")
    out["keys"]=after["keys"]
    out["registry_size"]=after["registry_size"]
    out["exact_fallback_keys"]=after.get("exact_fallback_keys",[])
    out["exact_fallback_replays"]=after.get("exact_fallback_replays",0)-before.get("exact_fallback_replays",0)
    if not 0<=out["exact_fallback_replays"]<=out["block_table_graph_replays"]:
        raise RuntimeError("Exact fallback graph accounting mismatch")
    return out


def sequence_comparison(ref,cand):
    if not ref or ref.keys()!=cand.keys():
        raise ValueError("Missing or extra request outputs")
    details=[]
    count=0
    for rid,x in ref.items():
        y=cand[rid]
        if len(x)!=len(y) or not x:
            raise ValueError("Output budget mismatch")
        count+=len(x)
        positions=[i for i,(a,b) in enumerate(zip(x,y)) if a!=b]
        if positions:
            details.append(dict(request_id=rid,first_difference=positions[0],
                                differing_positions=len(positions)))
    return dict(requests=len(ref),tokens=count,exact_requests=len(ref)-len(details),
                mismatched_requests=len(details),differing_positions=sum(d["differing_positions"] for d in details),
                exact=not details,details=details)


def latency_summary(rows,token_gaps):
    result={}
    for k in ("ttft_ms","tpot_ms","latency_ms","queue_ms"):
        values=[r[k] for r in rows]
        if any(v is None or not math.isfinite(v) or v<0 for v in values):
            raise RuntimeError("Invalid request latency")
        result[k]=dict(p50=quantile(values,.5),p95=quantile(values,.95),p99=quantile(values,.99))
    result["intertoken_ms"]=dict(p50=quantile(token_gaps,.5),p95=quantile(token_gaps,.95),
                                p99=quantile(token_gaps,.99))
    return result


def wave(torch,ex,b,c,work,isolated,*,token_budget=None,prefill_chunk=128):
    from isocline_infer.engine.scheduler import ContinuousBatchingScheduler
    from isocline_infer.engine.scheduler_config import SchedulerConfig
    from isocline_infer.engine.request import InferenceRequest
    token_budget=max(512,b*8) if token_budget is None else token_budget
    if not b<=token_budget<=4096 or prefill_chunk not in (128,256,512):
        raise ValueError("Unsupported scheduler batch budget")
    sc=ContinuousBatchingScheduler(ex,SimpleNamespace(stop_token_ids=set()),
        SchedulerConfig(max_running_requests=b,max_batched_tokens=token_budget,
                        prefill_chunk_size=prefill_chunk,enable_prefix_cache=False))
    if sc.decode_isolation!=isolated:
        raise RuntimeError("Unexpected scheduler isolation activation")
    graph=ex.decode_graphs
    before=graph.stats()
    mixed_before=ex.mixed_block_table_builds,ex.mixed_block_table_rows
    prefill_before=ex.mixed_prefill_builds,ex.mixed_prefill_tokens
    def rope_counts():
        return (getattr(ex.model.model,"_prefill_rope_batches",0),
                sum(getattr(l.self_attn,"_prefill_fused_rope_calls",0) for l in ex.model.model.layers),
                getattr(ex.model.model,"_decode_rope_batches",0),
                sum(getattr(l.self_attn,"_decode_fused_rope_calls",0) for l in ex.model.model.layers))
    rope_before=rope_counts()
    trace=[]
    execute=ex.execute_batch

    def traced(items,*,greedy=False):
        n=sum(i.is_decode for i in items)
        prefill=sum(len(i.token_ids) for i in items if not i.is_decode)
        if not greedy or any(i.is_decode and len(i.token_ids)!=1 for i in items):
            raise RuntimeError("Expected scheduler greedy single-token decode")
        g0,d0,e0=graph.replays,graph.block_graph_replays,graph.dynamic_eager_fallbacks
        mb0,mr0=ex.mixed_block_table_builds,ex.mixed_block_table_rows
        pb0,pt0=ex.mixed_prefill_builds,ex.mixed_prefill_tokens
        start=time.perf_counter()
        out=execute(items,greedy=greedy)
        elapsed=(time.perf_counter()-start)*1000
        trace.append(dict(kind="decode" if n==len(items) else ("mixed" if n else "prefill"),
            rows=len(items),decode_rows=n,prefill_tokens=prefill,executor_ms=elapsed,
            graph=graph.replays-g0,block_graph=graph.block_graph_replays-d0,
            padded_eager=graph.dynamic_eager_fallbacks-e0,
            mixed_block=ex.mixed_block_table_builds-mb0,
            mixed_block_rows=ex.mixed_block_table_rows-mr0,
            mixed_prefill=ex.mixed_prefill_builds-pb0,
            mixed_prefill_tokens=ex.mixed_prefill_tokens-pt0))
        return out

    ex.execute_batch=traced
    torch.cuda.synchronize()
    start=time.perf_counter()
    try:
        for r in work:
            sc.submit(InferenceRequest(r["id"],r["prompt"],max_new_tokens=r["cap"],ignore_eos=True))
        # Bounded by actual work, including a generous guard for planned deferral.
        step_limit=2*sum(len(r["prompt"])+r["cap"] for r in work)
        sc.run_until_complete(max_steps=step_limit)
        elapsed=time.perf_counter()-start
    finally:
        ex.execute_batch=execute
    if not math.isfinite(elapsed) or elapsed<=0:
        raise RuntimeError("Invalid wave time")
    stats=sc.stats()
    after=graph.stats()
    g=graph_delta(before,after,trace)
    mixed_steps=ex.mixed_block_table_builds-mixed_before[0]
    mixed_rows=ex.mixed_block_table_rows-mixed_before[1]
    if (mixed_steps!=sum(t["mixed_block"] for t in trace)
            or mixed_rows!=sum(t["mixed_block_rows"] for t in trace)
            or any(t["mixed_block"] not in (0,1)
                   or t["mixed_block_rows"]!=(t["decode_rows"] if t["mixed_block"] else 0)
                   or (t["mixed_block"] and (t["kind"]!="mixed" or t["graph"]))
                   for t in trace)
            or (not ex.mixed_block_decode and mixed_steps)):
        raise RuntimeError("Mixed direct attention accounting mismatch")
    prefill_steps=ex.mixed_prefill_builds-prefill_before[0]
    prefill_tokens=ex.mixed_prefill_tokens-prefill_before[1]
    if (prefill_steps!=sum(t["mixed_prefill"] for t in trace)
            or prefill_tokens!=sum(t["mixed_prefill_tokens"] for t in trace)
            or any(t["mixed_prefill"] not in (0,1)
                   or t["mixed_prefill_tokens"]!=(t["prefill_tokens"] if t["mixed_prefill"] else 0)
                   or (t["mixed_prefill"] and (t["kind"]=="decode" or t["graph"]))
                   or (t["mixed_prefill"] and not t["mixed_block"]
                       and os.environ.get(EXTENDED_FLAG,"0")!="1") for t in trace)):
        raise RuntimeError("Direct prefill accounting mismatch")
    rope_after=rope_counts()
    rope_batches=rope_after[0]-rope_before[0]
    rope_fused_calls=rope_after[1]-rope_before[1]
    decode_rope_batches=rope_after[2]-rope_before[2]
    decode_rope_calls=rope_after[3]-rope_before[3]
    if (decode_rope_calls!=decode_rope_batches*ex.model.config.num_hidden_layers
            or (os.environ.get(DECODE_ROPE_FLAG,"off")=="off" and decode_rope_batches)):
        raise RuntimeError("Decode RoPE host/capture accounting mismatch")
    rope_mode=os.environ.get(ROPE_FLAG,"off")
    if (rope_batches!=(prefill_steps if rope_mode in ("shared","fused") else 0)
            or rope_fused_calls!=(prefill_steps*ex.model.config.num_hidden_layers if rope_mode=="fused" else 0)):
        raise RuntimeError("Shared/fused RoPE activation accounting mismatch")
    expected=sum(r["cap"] for r in work)
    prompts=sum(len(r["prompt"]) for r in work)
    if (set(sc.finished)!={r["id"] for r in work} or sc.has_work
            or stats["generated_tokens"]!=expected or stats["preemptions"]!=0
            or stats["iterations"]!=len(trace)
            or sum(t["prefill_tokens"] for t in trace)!=prompts
            or sum(t["decode_rows"] for t in trace)!=expected-len(work)
            or stats["max_isolation_streak"]>MAX_DEFERRALS
            or stats["isolated_steps"]>g["block_table_graph_replays"]
            or (not isolated and stats["isolated_steps"])):
        raise RuntimeError("Scheduler wave accounting, capacity or isolation failure")
    outputs={};metrics=[];gaps=[]
    for r in work:
        req=sc.finished[r["id"]]
        if (req.state is not None or req.finish_reason!="length" or len(req.output_tokens)!=r["cap"]
                or len(req.token_times)!=r["cap"] or req.computed_work!=len(r["prompt"])+r["cap"]-1):
            raise RuntimeError("Request did not finish its exact budget")
        outputs[r["id"]]=req.output_tokens
        metrics.append(req.metrics())
        gaps.extend((v-u)*1000 for u,v in zip(req.token_times,req.token_times[1:]))
    ex.clear_prefix_cache()
    ex.cache.allocator.check_invariants()
    if ex.cache.requests or ex.cache.allocator.num_free!=ex.cache.num_blocks:
        raise RuntimeError("Leaked request or KV blocks")
    hist=Counter(t["kind"] for t in trace)
    decode_rows=expected-len(work)
    pure=[t for t in trace if t["kind"]=="decode"]
    pure_rows=sum(t["decode_rows"] for t in pure)
    pure_graph_rows=sum(t["decode_rows"] for t in pure if t["graph"])
    pure_graph_steps=sum(t["graph"] for t in pure)
    return dict(status="ok",elapsed_seconds=elapsed,output_tps=expected/elapsed,
        prompt_tps=prompts/elapsed,prompt_tokens=prompts,output_tokens=expected,
        processed_model_tokens=prompts+decode_rows,processed_model_tps=(prompts+decode_rows)/elapsed,
        native_prefill_token_fraction=prefill_tokens/prompts,
        completed=len(work),token_budget=token_budget,prefill_chunk_size=prefill_chunk,scheduler=stats,graph=g,
        graph_decode_row_fraction=g["direct_graph_decode_rows"]/decode_rows,
        pure_decode_graph_step_fraction=pure_graph_steps/max(1,len(pure)),
        pure_decode_graph_row_fraction=pure_graph_rows/max(1,pure_rows),
        pure_decode_full_coverage=bool(pure) and pure_graph_steps==len(pure),
        pure_decode_fallback_seconds=sum(t["executor_ms"] for t in pure if not t["graph"])/1000,

        step_kinds=dict(hist),latency=latency_summary(metrics,gaps),
        mixed_block_steps=mixed_steps,mixed_block_rows=mixed_rows,
        mixed_prefill_steps=prefill_steps,mixed_prefill_tokens=prefill_tokens,
        rope_batches=rope_batches,rope_fused_calls=rope_fused_calls,
        decode_rope_host_batches=decode_rope_batches,decode_rope_host_layer_calls=decode_rope_calls,
        mixed_direct_row_fraction=mixed_rows/decode_rows,
        executor_seconds_by_kind={k:sum(t["executor_ms"] for t in trace if t["kind"]==k)/1000
                                  for k in hist},
        output_sha256=digest(outputs),outputs=outputs,request_metrics=metrics,trace=trace)


def run_arm(torch,model,b,c,work,profile):
    from isocline_infer.engine.batch_executor import BatchedModelExecutor
    from benchmarks.run_linux_g32_mlp_model import release
    from benchmarks.run_gpu_roofline import gpu_snapshot
    direct=profile!="reference"
    isolated=profile in ("isolated","mixed_isolated")
    mixed=profile in (*MIXED_PROFILES[2:],*BUDGET_PROFILES,*ROPE_PROFILES,*COVERAGE_PROFILES,*SHAPE_PROFILES)
    direct_prefill=profile in (*BUDGET_PROFILES,*ROPE_PROFILES,*COVERAGE_PROFILES,*SHAPE_PROFILES)
    token_budget,prefill_chunk,extended=profile_settings(b,profile)
    if profile not in (*PROFILES,*MIXED_PROFILES,*PREFILL_PROFILES,*BUDGET_PROFILES,*ROPE_PROFILES,*COVERAGE_PROFILES,*SHAPE_PROFILES):
        raise ValueError("Unsupported scheduler profile")
    rope_mode="fused" if profile in (*COVERAGE_PROFILES,*SHAPE_PROFILES) else {"rope_shared":"shared","rope_fused":"fused"}.get(profile,"off")
    coverage={"coverage_relaxed":"relaxed","coverage_complete":"complete","shape_complete":"complete","shape_complete_rope":"complete"}.get(profile,"off")
    graph_cap=8 if coverage=="complete" else GRAPH_CAP
    exact_cap=(4 if b<=64 else 2) if profile in ("shape_exact","shape_exact_rope") else 0
    decode_rope="fused" if profile in ("shape_exact_rope","shape_complete_rope") else "off"
    os.environ.update({FLAG:str(int(direct)),GRAPH_FLAG:str(int(direct)),
        RAGGED_FLAG:"1",DYNAMIC_FLAG:"1",DYNAMIC_EAGER_FLAG:str(int(direct)),
        ISOLATE:str(int(isolated)),MIXED_FLAG:str(int(mixed)),PREFILL_FLAG:str(int(direct_prefill)),EXTENDED_FLAG:str(int(extended)),ROPE_FLAG:rope_mode,
        COVERAGE_FLAG:coverage,EXACT_FLAG:str(exact_cap),DECODE_ROPE_FLAG:decode_rope,
        "ISOCLINE_INFER_MAX_DECODE_GRAPHS":str(graph_cap)})
    torch.cuda.empty_cache()
    free,_=torch.cuda.mem_get_info()
    # Same admission bound for every arm, accounting for dynamic scratch
    # pool duplication and a conservative graph workspace margin.
    mem=memory_budget(b,c,free,True)
    # Extra conservative scratch allowance for wider packed MLP activations.
    # This is only admission arithmetic; actual peak remains recorded.
    mem["headroom_mib"]+=512+max(0,token_budget-max(512,b*8))*0.125
    mem["admitted"]=mem["estimated_pool_peak_mib"]+mem["headroom_mib"]<=mem["free_before_mib"]
    result=dict(profile=profile,token_budget=token_budget,prefill_chunk_size=prefill_chunk,
                extended_prefill=extended,rope_mode=rope_mode,coverage_mode=coverage,graph_cap=graph_cap,exact_cap=exact_cap,decode_rope=decode_rope,memory_budget=mem,gpu_before=gpu_snapshot())
    if not mem["admitted"]:
        result["status"]="skipped_memory_budget"
        return result
    ex=None
    try:
        torch.cuda.reset_peak_memory_stats()
        ex=BatchedModelExecutor(model,num_blocks=pool_blocks(b,c),block_size=16)
        if (ex.block_table_decode!=direct or ex.decode_graphs is None
                or ex.decode_graphs.dynamic_block_graph!=direct or ex.mixed_block_decode!=mixed
                or ex.decode_graphs.max_graphs!=graph_cap or ex.decode_graphs.exact_fallback.limit!=exact_cap or not ex.graph_greedy):
            raise RuntimeError("Unexpected executor eligibility")
        # Warm a complete identical workload on the SAME physical cache
        # and graph registry. It is never included in measured TPS.
        result["warmup"]=wave(torch,ex,b,c,work,isolated,token_budget=token_budget,prefill_chunk=prefill_chunk)
        # A second sighting of a rare exact shape in the timed wave must
        # not trigger a capture and distort the steady-state measurement.
        ex.decode_graphs.exact_fallback.frozen=True
        result["measured"]=wave(torch,ex,b,c,work,isolated,token_budget=token_budget,prefill_chunk=prefill_chunk)
        if exact_cap and result["warmup"]["graph"]["exact_fallback_keys"]!=result["measured"]["graph"]["exact_fallback_keys"]:
            raise RuntimeError("Auxiliary exact registry did not reuse warmed captures")
        if decode_rope=="fused" and not result["warmup"]["decode_rope_host_batches"]:
            raise RuntimeError("Decode RoPE was not captured or executed")
        if mixed and not extended and result["measured"]["mixed_block_steps"]<=0:
            raise RuntimeError("Mixed direct profile did not activate")
        if bool(result["measured"]["mixed_prefill_steps"])!=direct_prefill:
            raise RuntimeError("Unexpected direct prefill activation")
        result["warmup_parity"]=sequence_comparison(result["warmup"]["outputs"],result["measured"]["outputs"])
        result.update(status="ok",peak_allocated_mib=torch.cuda.max_memory_allocated()/MIB,
                      peak_reserved_mib=torch.cuda.max_memory_reserved()/MIB,gpu_after=gpu_snapshot())
        return result
    finally:
        if ex is not None:
            release(ex,list(ex.cache.requests.values()))
            del ex
        gc.collect();torch.cuda.empty_cache()


def qualify(sweeps,candidate,reference):
    matched=[{name:dict(status=s[p]["status"],executor_output_tps=s[p]["measured"]["output_tps"])
              for name,p in (("reference",reference),("candidate",candidate))} for s in sweeps]
    q=timing_gate(matched,"candidate",profiles=("reference","candidate"))
    parity=[sequence_comparison(s[reference]["measured"]["outputs"],s[candidate]["measured"]["outputs"])
            for s in sweeps]
    q["sequence_comparisons"]=parity
    q["sequence_parity"]=all(x["exact"] for x in parity)
    q["warmup_parity"]=all(s[p]["warmup_parity"]["exact"] for s in sweeps for p in (reference,candidate))
    ratios=[{k:s[candidate]["measured"]["latency"][k]["p95"]/
            max(1e-9,s[reference]["measured"]["latency"][k]["p95"]) for k in ("ttft_ms","tpot_ms")}
            for s in sweeps]
    q["p95_latency_ratios"]=ratios
    q["latency_gate"]=all(max(x.values())<=1.15 for x in ratios)
    q["experiment_qualified"]=q["speed_qualified"] and q["sequence_parity"] and q["warmup_parity"] and q["latency_gate"]
    q["production_qualified"]=False
    return q


def schedule_signature(wave):
    return [(t["kind"],t["rows"],t["decode_rows"],t["prefill_tokens"]) for t in wave["trace"]]


def run_case(torch,model,tok,b,c,report,persist,*,mixed_ablation=False,prefill_ablation=False,budget_ablation=False,rope_ablation=False,coverage_ablation=False,shape_ablation=False):
    work=workload(text_windows(tok,c+16,12),b,c)
    report.update(batch=b,context=c,workload_sha256=digest(work),requests=len(work),
                  prompt_lengths=[len(r["prompt"]) for r in work],caps=[r["cap"] for r in work],sweeps=[])
    profiles=SHAPE_PROFILES if shape_ablation else COVERAGE_PROFILES if coverage_ablation else ROPE_PROFILES if rope_ablation else BUDGET_PROFILES if budget_ablation else PREFILL_PROFILES if prefill_ablation else MIXED_PROFILES if mixed_ablation else PROFILES
    for order in (profiles,tuple(reversed(profiles))):
        sweep=dict(order=list(order),arms={})
        report["sweeps"].append(sweep);persist()
        for p in order:
            r=run_arm(torch,model,b,c,work,p)
            sweep["arms"][p]=r;persist()
            if r["status"]!="ok":
                print("SCHEDULER_SKIP",b,c,p,r["memory_budget"],flush=True)
                if budget_ablation:
                    continue
                return
            m=r["measured"]
            print("SCHEDULER_TIMING",b,c,p,m["output_tps"],m["step_kinds"],
                  "block_graph_rows",m["graph_decode_row_fraction"],
                  "pure_graph_steps",m["pure_decode_graph_step_fraction"],
                  "pure_graph_rows",m["pure_decode_graph_row_fraction"],
                  "pure_fallback_seconds",m["pure_decode_fallback_seconds"],
                  "exact_fallback_replays",m["graph"]["exact_fallback_replays"],
                  "decode_rope_host_calls",m["decode_rope_host_layer_calls"],
                  "isolated_steps",m["scheduler"]["isolated_steps"],
                  "mixed_block_steps",m["mixed_block_steps"],"mixed_direct_rows",m["mixed_direct_row_fraction"],
                  "direct_prefill_steps",m["mixed_prefill_steps"],"prefill_tokens",m["mixed_prefill_tokens"],
                  "prefill_coverage",m["native_prefill_token_fraction"],"processed_model_tps",m["processed_model_tps"],
                  "token_budget",m["token_budget"],"prefill_chunk",m["prefill_chunk_size"],
                  "rope_batches",m["rope_batches"],"rope_fused_layer_calls",m["rope_fused_calls"],
                  "executor_seconds",m["executor_seconds_by_kind"],
                  "p95_ttft",m["latency"]["ttft_ms"]["p95"],flush=True)
    arms=[s["arms"] for s in report["sweeps"]]
    comparisons=(("shape_exact","shape_reference"),("shape_exact_rope","shape_exact"),
        ("shape_exact_rope","shape_reference"),("shape_complete","shape_reference"),
        ("shape_complete_rope","shape_complete"),("shape_complete_rope","shape_reference")) if shape_ablation else (("coverage_relaxed","coverage_reference"),("coverage_complete","coverage_reference"),("coverage_complete","coverage_relaxed")) if coverage_ablation else (("rope_shared","rope_reference"),("rope_fused","rope_reference"),("rope_fused","rope_shared")) if rope_ablation else (tuple((p,"mixed_prefill") for p in BUDGET_PROFILES[1:])+
        (("prefill_budget2x","prefill_extended"),("prefill_budget2x_chunk256","prefill_budget2x"),
         ("prefill_budget4x_chunk512","prefill_budget2x_chunk256"))) if budget_ablation else (("mixed_prefill","mixed"),) if prefill_ablation else (("mixed","dynamic"),("mixed_isolated","isolated"),("mixed_isolated","mixed"),
                 ("mixed","isolated")) if mixed_ablation else (
                 ("dynamic","reference"),("isolated","reference"),("isolated","dynamic"))
    report["qualification"]={}
    for p,ref in comparisons:
        if budget_ablation and any(s[p]["status"]!="ok" or s[ref]["status"]!="ok" for s in arms):
            report["qualification"][f"{p}_vs_{ref}"]=dict(status="skipped_memory_budget",
                experiment_qualified=False,production_qualified=False)
            continue
        q=qualify(arms,p,ref)
        same=all(schedule_signature(s[p]["measured"])==schedule_signature(s[ref]["measured"]) for s in arms)
        q["schedule_parity"]=same
        if shape_ablation or coverage_ablation or rope_ablation or (p,ref) in (("mixed","dynamic"),("mixed_isolated","isolated"),("mixed_prefill","mixed"),("prefill_extended","mixed_prefill")):
            q["experiment_qualified"] &= same
        if shape_ablation and p in ("shape_exact","shape_exact_rope"):
            q["exact_fallback_active"]=all(s[p]["measured"]["graph"]["exact_fallback_replays"]>0 for s in arms)
            q["experiment_qualified"] &= q["exact_fallback_active"]
        if shape_ablation or coverage_ablation:
            q["pure_graph_step_fraction"]=[dict(candidate=s[p]["measured"]["pure_decode_graph_step_fraction"],
                reference=s[ref]["measured"]["pure_decode_graph_step_fraction"]) for s in arms]
            q["candidate_full_pure_decode_coverage"]=all(
                s[p]["measured"]["pure_decode_full_coverage"] for s in arms)
        if budget_ablation:
            q["deliberate_schedule_change"]=profile_settings(b,p)[:2]!=profile_settings(b,ref)[:2]
        report["qualification"][f"{p}_vs_{ref}"]=q
    print("SCHEDULER_CASE",b,c,json.dumps({k:{x:v[x] for x in
          ("speedups","speed_qualified","sequence_parity","latency_gate","experiment_qualified","status") if x in v}
          for k,v in report["qualification"].items()}),flush=True)
    persist()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-path",type=Path,required=True)
    p.add_argument("--output-dir",type=Path,required=True)
    p.add_argument("--cases",nargs="+",default=["32:256","64:256","128:512"])
    p.add_argument("--mixed-ablation",action="store_true",help="Compare mixed direct attention and isolation in a 2x2 ablation")
    p.add_argument("--mixed-parity-audit",action="store_true",help="Same-history mixed attention numerical isolation (not a speed benchmark)")
    p.add_argument("--mixed-prefill-ablation",action="store_true",help="Compare direct prefill against unchanged mixed decode")
    p.add_argument("--prefill-budget-ablation",action="store_true",help="Extend direct prefill and tune scheduler token budgets and chunks")
    p.add_argument("--prefill-rope-ablation",action="store_true",help="Compare shared RoPE and fused rotation/KV writes on optimized prefill schedules")
    p.add_argument("--decode-coverage-ablation",action="store_true",help="Compare relaxed graph padding and complete small-row capture coverage")
    p.add_argument("--shape-stable-ablation",action="store_true",help="Exact fallback graph reuse and fused decode RoPE")
    a=p.parse_args()
    if sum((a.mixed_ablation,a.mixed_parity_audit,a.mixed_prefill_ablation,a.prefill_budget_ablation,a.prefill_rope_ablation,a.decode_coverage_ablation,a.shape_stable_ablation))>1:
        p.error("Choose one mixed experiment")
    cases=parse_cases(a.cases)
    if a.output_dir.exists():
        p.error("Fresh output directory required")
    configure_linux_threading()
    from run_isocline_infer_v2 import plan,clean_environment
    from benchmarks.run_linux_tuned_w8a8 import overrides
    from benchmarks.run_linux_fused_w8a8_ablation import runtime_probe
    from benchmarks.profile_linux_smooth_w8a8 import load_profile_model
    settings=plan("small-fp16",model_path=a.model_path)["environment"]
    settings.update(overrides("tuned"))
    settings.update(ISOCLINE_INFER_BATCHED_GRAPH="1",ISOCLINE_INFER_PADDED_GRAPH="0",
        ISOCLINE_INFER_HIGH_CONCURRENCY_GRAPH="1",ISOCLINE_INFER_GRAPH_GREEDY="1",
        ISOCLINE_INFER_FUSED_GRAPH_METADATA="0",ISOCLINE_INFER_PACKED_BATCH_METADATA="1",
        ISOCLINE_INFER_COMPACT_DECODE_METADATA="1",ISOCLINE_INFER_VECTORIZED_DECODE="1",
        ISOCLINE_INFER_CHUNKED_DECODE="1",ISOCLINE_INFER_CHUNKED_DECODE_ALIGNMENT="1",
        ISOCLINE_INFER_COLD_PREFILL_GRAPH="0",ISOCLINE_INFER_W8A8_MODE="off",
        ISOCLINE_INFER_W8A8_GRAPH_PLAN="",ISOCLINE_INFER_EXPERIMENTAL_DECODE="off",
        ISOCLINE_INFER_ATTENTION_PRECISION="legacy",ISOCLINE_INFER_PACKED_QKV="0",
        ISOCLINE_INFER_PROFILE="0",ISOCLINE_INFER_REUSE_GRAPH_METADATA="1",
        ISOCLINE_INFER_MAX_DECODE_GRAPHS=str(GRAPH_CAP),ISOCLINE_INFER_GRAPH_MAX_CONTEXT="512",
        ISOCLINE_INFER_MAX_CONTEXT_PADDING_RATIO="2.0")
    settings.update({FLAG:"0",GRAPH_FLAG:"0",RAGGED_FLAG:"1",DYNAMIC_FLAG:"1",
                     DYNAMIC_EAGER_FLAG:"0",ISOLATE:"0",MIXED_FLAG:"0",PREFILL_FLAG:"0",EXTENDED_FLAG:"0",ROPE_FLAG:"off",COVERAGE_FLAG:"off",EXACT_FLAG:"0",DECODE_ROPE_FLAG:"off"})
    env=clean_environment(os.environ,settings)
    os.environ.clear();os.environ.update(env)
    import torch
    from transformers import AutoTokenizer
    from isocline_infer.models.weight_loader import load_model
    from isocline_infer.kernels.preload import preload_cuda_extensions
    from isocline_infer.models.block_table_decode import eligible_model
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0)!=(8,6):
        raise RuntimeError("SM86 CUDA required")
    a.output_dir.mkdir(parents=True)
    q=dict(complete=False,scope=__doc__,commit=subprocess.check_output(
        ["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),model=str(a.model_path),
        runtime=runtime_probe(),environment=settings,mixed_ablation=a.mixed_ablation,
        mixed_parity_audit=a.mixed_parity_audit,mixed_prefill_ablation=a.mixed_prefill_ablation,prefill_budget_ablation=a.prefill_budget_ablation,prefill_rope_ablation=a.prefill_rope_ablation,decode_coverage_ablation=a.decode_coverage_ablation,shape_stable_ablation=a.shape_stable_ablation,cases=[])
    filename=("shape_stable.json" if a.shape_stable_ablation else "decode_coverage.json" if a.decode_coverage_ablation else
              "prefill_rope.json" if a.prefill_rope_ablation else
              "prefill_budget.json" if a.prefill_budget_ablation else
              "mixed_prefill.json" if a.mixed_prefill_ablation else
              "mixed_parity.json" if a.mixed_parity_audit else
              "mixed_scheduler.json" if a.mixed_ablation else "dynamic_scheduler.json")
    if a.shape_stable_ablation:
        q["scope"]="Exact-shape direct fallback capture and fused decode RoPE with constant prefill; no HTTP comparison."
    if a.decode_coverage_ablation:
        q["scope"]="Actual continuous batching: bounded pure-decode graph coverage at fixed prefill, scheduler and RoPE settings; no HTTP comparison."
    if a.prefill_rope_ablation:
        q["scope"]="Actual continuous batching: shared RoPE and fused rotation/KV writes on identical prefill schedules; no HTTP comparison."
    if a.prefill_budget_ablation:
        q["scope"]="Actual continuous batching: extended native prefill and deliberate budget/chunk schedule variations; no HTTP comparison."
    if a.mixed_parity_audit:
        q["scope"]="Same-history mixed attention audit; measured wave time is not serving throughput."
    def persist(): save(a.output_dir/filename,q)
    persist()
    model=load_profile_model(torch,load_model,a.model_path)
    preload_cuda_extensions()
    if not eligible_model(model,torch):
        raise RuntimeError("Expected ordinary FP16 SM86 Qwen2.5-0.5B")
    tok=AutoTokenizer.from_pretrained(str(a.model_path),local_files_only=True)
    try:
        with torch.inference_mode():
            for b,c in cases:
                report={}
                q["cases"].append(report);persist()
                if a.mixed_parity_audit:
                    from benchmarks.run_linux_mixed_parity import run_case as audit_case
                    audit_case(torch,model,tok,b,c,report,persist)
                else:
                    run_case(torch,model,tok,b,c,report,persist,mixed_ablation=a.mixed_ablation,prefill_ablation=a.mixed_prefill_ablation,budget_ablation=a.prefill_budget_ablation,rope_ablation=a.prefill_rope_ablation,coverage_ablation=a.decode_coverage_ablation,shape_ablation=a.shape_stable_ablation)
            q["complete"]=True
    finally:
        persist()


if __name__=="__main__":
    main()
