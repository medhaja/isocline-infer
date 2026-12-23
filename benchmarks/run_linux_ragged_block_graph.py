"""Variable-context direct PagedAttention graphs, fixed teacher histories.

Compare gathered reference (normal graph at C16/C32, eager above C32),
direct ragged eager and direct ragged graph. Rotate request order on
each step. Independent physical KV caches; no HTTP or scheduler claim.
"""
import argparse
import gc
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import time

from benchmarks.benchmark_cross_engine import digest,save
from benchmarks.run_linux_fp16_comparison import ROOT,configure_linux_threading
from benchmarks.run_linux_attention_quality import text_windows,logit_metrics,summarize
from benchmarks.run_linux_high_batch_w8a8 import timing_gate
from benchmarks.run_linux_scaling_preflight import pool_blocks,budget
from isocline_infer.models.block_table_decode import FLAG,GRAPH_FLAG,RAGGED_FLAG,RAGGED_ROWS

PROFILES=("reference","direct_eager","direct_graph")
CONTEXTS=(128,256,512)


def parse_cases(values):
    cases=tuple(tuple(map(int,v.split(":"))) for v in values)
    if (not cases or len(set(cases))!=len(cases)
            or any(len(c)!=2 or c[0] not in RAGGED_ROWS or c[1] not in CONTEXTS for c in cases)):
        raise ValueError("Unique rows 16/32/64/128/256 and contexts 128/256/512 required")
    return cases


def source_contexts(context,sources):
    if context not in CONTEXTS or not 2<=sources<=12:
        raise ValueError("Unsupported fixture")
    # Deterministic distinct contexts from 50% of max through max inclusive.
    return [context//2+i*(context-context//2)//(sources-1) for i in range(sources)]


def row_order(batch,step):
    if batch<=0 or step<0:
        raise ValueError("Invalid row order")
    offset=(step*7)%batch
    return list(range(offset,batch))+list(range(offset))


def restore(values,order):
    if len(values)!=len(order) or set(order)!=set(range(len(order))):
        raise ValueError("Invalid row permutation")
    result=[None]*len(values)
    for index,value in zip(order,values):
        result[index]=value
    return result


def greedy_comparison(ref,arm,sources):
    if not ref or len(ref)!=len(arm):
        raise ValueError("Incomplete greedy histories")
    diffs=[]
    for step,(a,b) in enumerate(zip(ref,arm)):
        if len(a)!=len(b) or len(a)<sources:
            raise ValueError("Incomplete greedy rows")
        for i,(x,y) in enumerate(zip(a,b)):
            if x!=y:
                diffs.append(dict(step=step,row=i,source=i%sources,reference=x,candidate=y))
    return dict(rows=sum(map(len,arm)),mismatches=len(diffs),
                distinct_source_steps=len({(d["source"],d["step"]) for d in diffs}),
                details=diffs)


def graph_proof(stats,steps,direct):
    expected=1+steps
    return (stats.get("captures")==2 and stats.get("replays")==expected
            and stats.get("greedy_replays")==steps
            and stats.get("block_table_graph_replays")== (expected if direct else 0)
            and (not direct or stats.get("block_table_graph_updates")==expected-2)
            and len(stats.get("keys",[]))==2
            and all(k.endswith(":block")==direct for k in stats["keys"]))


def seed_ragged(torch,ex,rows,b,histories):
    from isocline_infer.engine.batch import BatchItem
    states=[]
    ex.cache.keys.zero_();ex.cache.values.zero_()
    for i,(tokens,h) in enumerate(zip(rows,histories)):
        state=ex.create_request(f"source-{i}")
        states.append(state)
        start=0
        while start<h:
            end=min(start+128,h)
            # Avoid a one-token prefill tail becoming a graph capture.
            if h-end==1:
                end-=1
            ex.execute_batch([BatchItem(state,tokens[start:end])])
            start=end
        if state.length!=h:
            raise RuntimeError("Incorrect prefill history")
    for i in range(len(rows),b):
        src=states[i%len(rows)];h=histories[i%len(rows)]
        state=ex.create_request(f"replica-{i}")
        states.append(state)
        ex.cache.reserve(state,h)
        old=torch.tensor(src.block_table,device=ex.device,dtype=torch.long)
        new=torch.tensor(state.block_table,device=ex.device,dtype=torch.long)
        for x in (ex.cache.keys,ex.cache.values):
            x.index_copy_(1,new,x.index_select(1,old))
        ex.cache.commit(state,h)
    if len({p for s in states for p in s.block_table})!=sum(s.num_blocks for s in states):
        raise RuntimeError("Physical block ownership not independent")
    return states


def timed_decode(torch,executor,batch):
    """Time the complete synchronized greedy executor call."""
    torch.cuda.synchronize()
    start=time.perf_counter()
    out=executor.execute_batch(batch,greedy=True)
    return out,time.perf_counter()-start


def run_arm(torch,model,rows,b,c,a,profile,contexts):
    from isocline_infer.engine.batch import BatchItem
    from isocline_infer.engine.batch_executor import BatchedModelExecutor
    from benchmarks.run_linux_g32_mlp_model import release
    from benchmarks.run_gpu_roofline import gpu_snapshot
    from isocline_infer.models import w8a8_model,chunked_decode
    direct=profile!="reference"
    graph=profile=="direct_graph" or (profile=="reference" and b<=32)
    os.environ.update({FLAG:str(int(direct)),GRAPH_FLAG:str(int(direct and graph)),
                       RAGGED_FLAG:"1", "ISOCLINE_INFER_BATCHED_GRAPH":str(int(graph)),
                       "ISOCLINE_INFER_HIGH_CONCURRENCY_GRAPH":str(int(graph))})
    torch.cuda.empty_cache()
    free,_=torch.cuda.mem_get_info()
    # Conservative max-context pool; deliberately identical across arms.
    mem=budget(b,c,free,graph=False)
    if graph:
        mem["headroom_mib"]+=512
        mem["admitted"]=mem["estimated_pool_peak_mib"]+mem["headroom_mib"]<=mem["free_before_mib"]
    result=dict(profile=profile,direct=direct,graph=graph,source_contexts=contexts,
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
        if ex.block_table_decode!=direct or bool(ex.decode_graphs)!=graph:
            raise RuntimeError("Unexpected ragged eligibility")
        if graph and ex.decode_graphs.block_table_graph!=direct:
            raise RuntimeError("Unexpected direct graph setting")
        states=seed_ragged(torch,ex,rows,b,histories)
        if ex.block_table_builds or (graph and ex.decode_graphs.stats()["captures"]):
            raise RuntimeError("Decode path activated during prefill")

        def inputs(step,order):
            return [BatchItem(states[i],[rows[i%len(rows)][histories[i%len(rows)]+step]],
                              is_decode=True) for i in order]

        logits=ex.execute_batch(inputs(0,row_order(b,0)),greedy=False)
        if logits.shape!=(b,model.config.vocab_size) or not bool(torch.isfinite(logits).all()):
            raise RuntimeError("Invalid full-logit probe")
        probe=logits.detach().cpu()
        del logits
        times,greedy=[],[]
        for step in range(1,a.warmup+a.steps+1):
            order=row_order(b,step)
            batch=inputs(step,order)
            out,elapsed=timed_decode(torch,ex,batch)
            if out.shape!=(b,) or not math.isfinite(elapsed) or elapsed<=0:
                raise RuntimeError("Invalid timed output")
            greedy.append(restore(out.detach().cpu().tolist(),order))
            if step>a.warmup:
                times.append(elapsed*1000)
        if any(s.length!=contexts[i%len(rows)] for i,s in enumerate(states)):
            raise RuntimeError("Incorrect final lengths")
        expected=1+a.warmup+a.steps
        if ex.block_table_builds!=(expected if direct else 0) or w8a8_model.stats():
            raise RuntimeError("Unexpected ragged or W8A8 execution costs")
        gs=ex.decode_graphs.stats() if graph else None
        if graph and not graph_proof(gs,a.warmup+a.steps,direct):
            raise RuntimeError(f"Unexpected graph proof: {gs}")
        result.update(status="ok",executor_output_tps=b*a.steps*1000/sum(times),
                      median_ms=statistics.median(times),samples_ms=times,greedy=greedy,
                      graph_stats=gs,block_table_builds=ex.block_table_builds,
                      metadata=ex.memory_stats()["packed_batch_metadata"],
                      peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                      peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
                      gpu_after=gpu_snapshot())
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
            print("RAGGED_TIMING",b,c,p,arm["executor_output_tps"],flush=True)
        for p,ref in (("direct_eager","reference"),("direct_graph","reference"),
                      ("direct_graph","direct_eager")):
            arm=sweep["arms"][p]
            q=dict(probe=summarize([logit_metrics(torch,probes[ref],probes[p],labels)]),
                   greedy=greedy_comparison(sweep["arms"][ref]["greedy"],arm["greedy"],a.sources))
            arm["vs_"+ref]=q
            print("RAGGED_QUALITY",b,c,p,ref,q["probe"]["diagnostic_gate"],
                  q["probe"]["bitwise_exact"],q["greedy"]["mismatches"],flush=True)
        del probes;persist()
    for p in PROFILES[1:]:
        q=timing_gate([s["arms"] for s in report["sweeps"]],p,profiles=PROFILES)
        parity=all(s["arms"][p]["vs_reference"]["probe"]["diagnostic_gate"]
                   and s["arms"][p]["vs_reference"]["greedy"]["mismatches"]==0
                   for s in report["sweeps"])
        exact=(p!="direct_graph" or all(
            s["arms"][p]["vs_direct_eager"]["probe"]["bitwise_exact"]
            and s["arms"][p]["vs_direct_eager"]["greedy"]["mismatches"]==0
            for s in report["sweeps"]))
        q.update(reference_parity=parity,direct_graph_parity=exact,
                 experiment_qualified=parity and exact and q["speed_qualified"],
                 production_qualified=False)
        report["qualification"][p]=q
    print("RAGGED_CASE",b,c,json.dumps(report["qualification"]),flush=True)
    persist()


def main(*,case_runner=run_case,scope=__doc__,report_name="ragged_block_graph.json",
         extra_settings=None,default_cases=None,min_batch=16):
    p=argparse.ArgumentParser(description=scope)
    p.add_argument("--model-path",type=Path,required=True)
    p.add_argument("--output-dir",type=Path,required=True)
    p.add_argument("--cases",nargs="+",default=default_cases or ["32:256","64:256","128:256","256:256","128:512","256:512"])
    p.add_argument("--sources",type=int,default=12)
    p.add_argument("--warmup",type=int,default=2)
    p.add_argument("--steps",type=int,default=12)
    a=p.parse_args()
    cases=parse_cases(a.cases)
    if any(b<min_batch for b,_ in cases):
        p.error(f"Minimum batch {min_batch}")
    if (a.output_dir.exists() or not 2<=a.sources<=12 or not 2<=a.warmup<=8
            or not 4<=a.steps or a.warmup+a.steps+1>16):
        p.error("Fresh output, 2..12 sources, 2..8 warmup, total steps+1 <=16")
    configure_linux_threading()
    from run_isocline_infer_v2 import plan,clean_environment
    from benchmarks.run_linux_tuned_w8a8 import overrides
    from benchmarks.run_linux_fused_w8a8_ablation import runtime_probe
    from benchmarks.profile_linux_smooth_w8a8 import load_profile_model
    settings=plan("small-fp16",model_path=a.model_path)["environment"]
    settings.update(overrides("tuned"))
    settings.update(ISOCLINE_INFER_BATCHED_GRAPH="0",ISOCLINE_INFER_PADDED_GRAPH="0",
        ISOCLINE_INFER_HIGH_CONCURRENCY_GRAPH="0",ISOCLINE_INFER_FUSED_GRAPH_METADATA="0",
        ISOCLINE_INFER_PACKED_BATCH_METADATA="1",ISOCLINE_INFER_COMPACT_DECODE_METADATA="1",
        ISOCLINE_INFER_VECTORIZED_DECODE="1",ISOCLINE_INFER_CHUNKED_DECODE="1",
        ISOCLINE_INFER_CHUNKED_DECODE_ALIGNMENT="1",ISOCLINE_INFER_COLD_PREFILL_GRAPH="0",
        ISOCLINE_INFER_W8A8_MODE="off",ISOCLINE_INFER_W8A8_GRAPH_PLAN="",
        ISOCLINE_INFER_EXPERIMENTAL_DECODE="off",ISOCLINE_INFER_ATTENTION_PRECISION="legacy",
        ISOCLINE_INFER_PACKED_QKV="0",ISOCLINE_INFER_PROFILE="0",
        ISOCLINE_INFER_REUSE_GRAPH_METADATA="1",ISOCLINE_INFER_MAX_DECODE_GRAPHS="4",
        ISOCLINE_INFER_MAX_CONTEXT_PADDING_RATIO="2.0")
    settings.update({FLAG:"0",GRAPH_FLAG:"0",RAGGED_FLAG:"1"})
    if extra_settings:
        settings.update(extra_settings)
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
    q=dict(complete=False,scope=scope,runtime=runtime_probe(),model=str(a.model_path),
           commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
           sources=a.sources,warmup=a.warmup,steps=a.steps,environment=settings,cases=[])
    def persist():save(a.output_dir/report_name,q)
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
                case_runner(torch,model,tok,b,c,a,report,persist)
            q["complete"]=True
    finally:
        persist()


if __name__=="__main__":
    main()
