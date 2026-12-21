"""High-concurrency baseline on owner hardware; no unsupported graph lifting.

Host: actual scheduler/allocator/prefix code, synthetic histories and CPU
metadata construction, no transformer execution or PCIe. Compare original
prefix scan against the fast path with identical request/allocator trajectories.
GPU: real calibrated Qwen model, synthetic physical K/V histories, fixed token
inputs, executor timing (not generation quality or HTTP throughput).
"""
import argparse
import gc
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time
from types import SimpleNamespace,MethodType

from benchmarks.benchmark_cross_engine import digest,save
from benchmarks.run_linux_fp16_comparison import ROOT,configure_linux_threading

WIDTHS=(32,64,128,256)
CONTEXTS=(256,512,1024)
BLOCK=16
KV_BYTES=12288
MIB=2**20


def parse_cases(values):
    if values is None:
        return [(b,c) for b in WIDTHS for c in CONTEXTS]
    out=[]
    for v in values:
        b,c=map(int,v.split(":"))
        if b not in WIDTHS or c not in CONTEXTS or (b,c) in out:
            raise ValueError("Expected unique C32/64/128/256:256/512/1024 cases")
        out.append((b,c))
    if not out:
        raise ValueError("Empty case list")
    return out


def pool_blocks(b,context,extra=0):
    return b*((context+extra+BLOCK-1)//BLOCK)


def budget(b,context,free_bytes,*,graph):
    kv=pool_blocks(b,context)*BLOCK*KV_BYTES
    # The current padded graph constructor transiently reallocates the KV
    # pool when reserving scratch. Eager >32 cases do not create that pool.
    peak_pool=2*kv+32*KV_BYTES if graph else kv
    margin=1024*MIB
    return dict(pool_mib=kv/MIB,estimated_pool_peak_mib=peak_pool/MIB,
                headroom_mib=margin/MIB,free_before_mib=free_bytes/MIB,
                admitted=peak_pool+margin<=free_bytes)


def median_fields(samples):
    if not samples or any(set(s)!=set(samples[0]) for s in samples):
        raise ValueError("Inconsistent profile samples")
    if any(not math.isfinite(v) or v<0 for s in samples for v in s.values()):
        raise ValueError("Invalid nonfinite/negative timing")
    return {k:statistics.median(s[k] for s in samples) for k in samples[0]}


def legacy_ensure_free(self,required):
    """Pre-V3 implementation, kept only as the matched benchmark control."""
    from isocline_infer.memory.block_allocator import OutOfBlocksError
    if required<0:
        raise ValueError("Invalid block requirement")
    evictable=sum(self.allocator.ref_count(e.block_id)==1 for e in self.entries.values())
    if required>self.allocator.num_free+evictable:
        raise OutOfBlocksError("Insufficient free or evictable KV blocks")
    while self.allocator.num_free<required:
        if not self.evict_one():
            raise OutOfBlocksError("Unable to reclaim KV blocks")


def host_case(torch,b,context,prefix_enabled,legacy,warmup,steps):
    from isocline_infer.engine.batch_executor import BatchedModelExecutor
    from isocline_infer.engine.prefix_executor import PrefixModelExecutor
    from isocline_infer.engine.packed_metadata import plan_metadata
    from isocline_infer.engine.request import InferenceRequest
    from isocline_infer.engine.scheduler import ContinuousBatchingScheduler
    from isocline_infer.engine.scheduler_config import SchedulerConfig
    from isocline_infer.memory.paged_cache import PagedKVCache
    from isocline_infer.memory.prefix_cache import PrefixCache

    # Real cache/allocator methods, tiny dummy tensors on CPU. No dummy
    # tensor is ever treated as model-generated KV data.
    cfg=SimpleNamespace(num_hidden_layers=1,num_key_value_heads=1,head_dim=1,
                       max_position_embeddings=4096,vocab_size=151936)
    retired=b//4 if prefix_enabled else 0
    nblocks=pool_blocks(b+retired,context,warmup+steps+2)+16
    times={}
    counters={}
    def timed(name,fn):
        start=time.perf_counter()
        out=fn()
        times[name]=times.get(name,0.)+(time.perf_counter()-start)*1000
        counters[name]=counters.get(name,0)+1
        return out

    class HostExecutor(BatchedModelExecutor):
        def __init__(self):
            self.model=SimpleNamespace(config=cfg)
            self.cache=PagedKVCache(cfg,num_blocks=nblocks,block_size=BLOCK,device="cpu",dtype=torch.float16)
            self.prefix=PrefixCache(self.cache)
            self.cow_count=0
            self.graph_greedy=True
            self.max_batch_tokens=0
            self.max_batch_requests=0
            self.device=torch.device("cpu")

        def release_request(self,state):
            self.cache.release_request(state)

        def execute_batch(self,items,*,greedy=False):
            # Scheduler is unmodified. These are the real executor's
            # host operations with GPU forward replaced by fixed token IDs.
            if not greedy or len(items)!=b or any(not i.is_decode or len(i.token_ids)!=1 for i in items):
                raise RuntimeError("Host fixture escaped fixed pure decode")
            def preflight():
                seen=set()
                required=0
                for item in items:
                    self.cache.validate_state(item.state)
                    if item.state.request_id in seen or any(t<0 or t>=cfg.vocab_size for t in item.token_ids):
                        raise RuntimeError("Invalid synthetic decode item")
                    seen.add(item.state.request_id)
                    required+=self.additional_blocks(item.state,len(item.token_ids))
                self.prefix.ensure_free(required)
            timed("preflight_ms",preflight)
            def reserve():
                for item in items:
                    self._prepare_append(item.state,len(item.token_ids))
                    self.cache.reserve(item.state,len(item.token_ids))
            timed("reserve_ms",reserve)
            packed=timed("metadata_lists_ms",lambda:plan_metadata(self.cache,items))
            tokens,positions,writes,last,reads,_=packed
            timed("metadata_cpu_tensor_ms",lambda:torch.tensor(tokens+positions+writes+last+reads,dtype=torch.long))
            if len(tokens)!=b or len(reads)!=sum(i.state.length+1 for i in items):
                raise RuntimeError("Synthetic metadata accounting mismatch")
            def commit():
                for item in items:
                    self.cache.commit(item.state,1)
            timed("commit_ms",commit)
            self.max_batch_tokens=max(self.max_batch_tokens,len(tokens))
            self.max_batch_requests=max(self.max_batch_requests,len(items))
            return torch.full((b,),7,dtype=torch.long)

    ex=HostExecutor()
    sc=ContinuousBatchingScheduler(ex,SimpleNamespace(stop_token_ids=set()),
        SchedulerConfig(max_running_requests=b,max_batched_tokens=b,prefill_chunk_size=128,
                        enable_prefix_cache=prefix_enabled))
    def prompt(i):
        # Distinct first token => no accidental sharing in the active
        # or retired histories. Cached entries exercise availability scans.
        return [100+i]+[(j*17+23)%10000+1000 for j in range(context-1)]
    for i in range(retired):
        state=ex.create_request(f"retired-{i}")
        ex.cache.reserve(state,context)
        ex.cache.commit(state,context)
        ex.prefix.publish(state,prompt(i+b))
        ex.release_request(state)
    for i in range(b):
        req=InferenceRequest(f"live-{i}",prompt(i),max_new_tokens=warmup+steps+2,ignore_eos=True)
        sc.submit(req)
    sc._admit_waiting()
    for req in sc.running.values():
        ex.cache.reserve(req.state,context)
        ex.cache.commit(req.state,context)
        if prefix_enabled:
            ex.prefix.publish(req.state,req.prompt_tokens)
        req.output_tokens.append(11)
    # Instrumented timings within the real scheduler and prefix calls.
    ensure=MethodType(legacy_ensure_free,ex.prefix) if legacy else ex.prefix.ensure_free
    publish=ex.prefix.publish
    plan=sc._plan_batch
    ex.prefix.ensure_free=lambda required:timed("ensure_free_ms",lambda:ensure(required))
    ex.prefix.publish=lambda state,tokens:timed("publish_ms",lambda:publish(state,tokens))
    sc._plan_batch=lambda *args,**kw:timed("plan_ms",lambda:plan(*args,**kw))
    samples=[]
    try:
        for step in range(warmup+steps):
            times.clear()
            counters.clear()
            # Fixed field set even with prefix off.
            times.update({k:0. for k in ("ensure_free_ms","publish_ms")})
            start=time.perf_counter()
            events=sc.step()
            times["scheduler_step_ms"]=(time.perf_counter()-start)*1000
            timed("snapshot_ms",lambda:(sc.stats(),PrefixModelExecutor.memory_stats(ex),ex.prefix.stats()))
            if len(events)!=b or any(token!=7 for _,token in events) or sc.total_preemptions or len(sc.running)!=b:
                raise RuntimeError("Synthetic scheduler trajectory changed")
            times["host_with_snapshot_ms"]=times["scheduler_step_ms"]+times["snapshot_ms"]
            times["ensure_free_calls"]=counters.get("ensure_free_ms",0)
            times["publish_calls"]=counters.get("publish_ms",0)
            if step>=warmup:
                samples.append(dict(times))
        ex.cache.allocator.check_invariants()
        trajectory=digest(dict(requests=[(r.request_id,r.state.length,r.state.block_table,r.output_tokens)
                                         for r in sc.running.values()],
                               counts=ex.cache.allocator.ref_counts,
                               entries=[(k.hex(),e.block_id) for k,e in ex.prefix.entries.items()]))
        return dict(median=median_fields(samples),samples=samples,trajectory_sha256=trajectory,
                    cached_blocks=len(ex.prefix.entries),retired_requests=retired,
                    free_blocks=ex.cache.allocator.num_free,generated_tokens=sc.total_generated_tokens)
    finally:
        for req in list(sc.running.values()):
            ex.release_request(req.state)
        ex.prefix.clear()
        ex.cache.allocator.check_invariants()
        if ex.cache.allocator.num_free!=nblocks or ex.cache.requests or ex.prefix.entries:
            raise RuntimeError("Synthetic host fixture leaked blocks")


def run_host(a,cases,commit):
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    q=dict(complete=False,commit=commit,scope="actual scheduler and allocator; synthetic physical history, CPU only; inclusive nested timing fields; no HTTP, PCIe, GPU or model math",
           cpu=platform.processor(),platform=platform.platform(),python=platform.python_version(),torch=str(torch.__version__),
           cases=[],warmup=a.host_warmup,steps=a.host_steps)
    def persist(): save(a.output_dir/"host.json",q)
    persist()
    for b,c in cases:
        for prefix in (False,True):
            row=dict(batch=b,context=c,prefix=prefix,repeats=[])
            q["cases"].append(row)
            # Reverse order for the second sweep, same synthetic fixture.
            for order in ((True,False),(False,True)):
                sweep={}
                row["repeats"].append(sweep)
                for legacy in order:
                    name="legacy" if legacy else "fast"
                    sweep[name]=host_case(torch,b,c,prefix,legacy,a.host_warmup,a.host_steps)
                    persist()
                if sweep["legacy"]["trajectory_sha256"]!=sweep["fast"]["trajectory_sha256"]:
                    raise RuntimeError("Fast path changed scheduler/allocator trajectory")
                l=sweep["legacy"]["median"]["host_with_snapshot_ms"]
                f=sweep["fast"]["median"]["host_with_snapshot_ms"]
                sweep["host_speedup"]=l/f
                print("HOST",b,c,"prefix",prefix,"legacy_ms",round(l,3),"fast_ms",round(f,3),
                      "speedup",round(l/f,3),flush=True)
            row["min_speedup"]=min(s["host_speedup"] for s in row["repeats"])
            persist()
    q["complete"]=True
    persist()


def gpu_case(torch,model,b,context,warmup,steps,*,probe_sink=None,trace_rows=None,probe_only=False):
    from isocline_infer.engine.batch import BatchItem
    from isocline_infer.engine.batch_executor import BatchedModelExecutor
    from isocline_infer.models.w8a8_model import reset_stats
    from isocline_infer.models import chunked_decode
    from benchmarks.run_linux_g32_mlp_model import release
    from benchmarks.run_gpu_roofline import gpu_snapshot
    # Existing graph registry cannot capture >32 rows. Do not claim a
    # graph at those widths; bypass its otherwise unused scratch allocation.
    from isocline_infer.engine.batched_graph import HIGH_GRAPH_FLAG
    high_graph=(b>32 and os.environ.get(HIGH_GRAPH_FLAG,"0")=="1")
    graph=b<=32 or high_graph
    os.environ["ISOCLINE_INFER_BATCHED_GRAPH"]="1" if graph else "0"
    torch.cuda.empty_cache()
    free,_=torch.cuda.mem_get_info()
    mem=budget(b,context,free,graph=graph)
    row=dict(batch=b,context_limit=context,graph_registry_enabled=graph,memory_budget=mem,
             gpu_before=gpu_snapshot(),history_start=context-warmup-steps-1)
    if not mem["admitted"]:
        row.update(status="skipped_memory_budget")
        return row
    ex=None
    states=[]
    try:
        reset_stats()
        chunked_decode.reset_stats()
        torch.cuda.reset_peak_memory_stats()
        ex=BatchedModelExecutor(model,num_blocks=pool_blocks(b,context),block_size=BLOCK)
        ex.profile=True
        history=row["history_start"]
        if history<=0:
            raise ValueError("Insufficient context for decode steps")
        for i in range(b):
            state=ex.create_request(f"scale-{i}")
            states.append(state)
            ex.cache.reserve(state,history)
            ex.cache.commit(state,history)
        # Physical, non-shared, finite random FP16 K/V; no prompt processing
        # is included. This is a shape/performance fixture, not real history.
        torch.manual_seed(8123+b+context)
        ex.cache.keys.uniform_(-.25,.25)
        ex.cache.values.uniform_(-.25,.25)
        torch.cuda.synchronize()
        # Check full logits once on this synthetic KV fixture outside
        # the timed steps. Avoid an extra non-greedy graph capture.
        registry=ex.decode_graphs
        if not high_graph:
            ex.decode_graphs=None
        try:
            from contextlib import nullcontext
            from benchmarks.chunked_decode_trace import trace_attention
            tracing=trace_attention(torch,trace_rows) if trace_rows is not None else nullcontext()
            with tracing:
                logits=ex.execute_batch([BatchItem(s,[42+i],is_decode=True) for i,s in enumerate(states)])
            if logits.shape!=(b,model.config.vocab_size) or not torch.isfinite(logits).all().item():
                raise RuntimeError("Invalid synthetic full-logit probe")
            row["finite_logit_probe"]=True
            if probe_sink is not None:
                probe_sink["logits"]=logits.detach().cpu()
                probe_sink["greedy"]=[]
            del logits
        finally:
            ex.decode_graphs=registry
        if high_graph:
            if registry is None or registry.replays!=1 or registry.captures!=1:
                raise RuntimeError("Full-logit high-concurrency graph did not replay")
            row["full_probe_graph"]=registry.stats()
            # Full logits and greedy graph pools need not coexist. Preserve
            # stats, but release the full-logit entry before greedy capture.
            registry.entries.clear()
            gc.collect()
            torch.cuda.empty_cache()
        if probe_only:
            return dict(row,status="ok",probe_only=True)
        samples=[]
        for step in range(warmup+steps):
            items=[BatchItem(s,[100+(i*17+step)%10000],is_decode=True) for i,s in enumerate(states)]
            torch.cuda.synchronize()
            start_event=torch.cuda.Event(enable_timing=True)
            end_event=torch.cuda.Event(enable_timing=True)
            measured=step>=warmup
            if measured:
                torch.cuda.nvtx.range_push("isocline_scaling_measured")
            try:
                start=time.perf_counter()
                start_event.record()
                out=ex.execute_batch(items,greedy=True)
                end_event.record()
                end_event.synchronize()
                wall=(time.perf_counter()-start)*1000
            finally:
                if measured:
                    torch.cuda.nvtx.range_pop()
            if out.shape!=(b,) or out.dtype!=torch.long or not bool(((out>=0)&(out<model.config.vocab_size)).all().item()):
                raise RuntimeError("Invalid synthetic greedy output")
            if probe_sink is not None:
                probe_sink["greedy"].append(out.detach().cpu())
            if measured:
                sample=dict(ex.last_profile,wall_ms=wall,stream_span_ms=start_event.elapsed_time(end_event))
                samples.append(sample)
        if any(s.length!=context for s in states):
            raise RuntimeError("Invalid final history length")
        stats=ex.memory_stats()
        g=stats.get("decode_graphs")
        row.update(status="ok",samples=samples,median=median_fields(samples),
                   graph=g,packed_metadata=stats.get("packed_batch_metadata"),
                   w8a8=stats.get("w8a8"),paired=stats.get("experimental_decode"),
                   chunked=chunked_decode.stats(),
                   peak_allocated_mib=torch.cuda.max_memory_allocated()/MIB,
                   peak_reserved_mib=torch.cuda.max_memory_reserved()/MIB,
                   gpu_after=gpu_snapshot())
        row["executor_output_tps"]=b*1000/row["median"]["wall_ms"]
        print("GPU",b,context,"TPS",round(row["executor_output_tps"],1),
              "median_step_ms",round(row["median"]["wall_ms"],3),
              "replays",g.get("replays") if g else 0,flush=True)
        return row
    finally:
        if ex is not None:
            release(ex,states)
            del ex
        gc.collect()
        torch.cuda.empty_cache()


def compare_probes(torch,ref,cand):
    """All full-probe rows; compare in bounded CPU slices."""
    a,b=ref["logits"],cand["logits"]
    if a.shape!=b.shape or len(ref["greedy"])!=len(cand["greedy"]):
        raise ValueError("Probe shapes differ")
    result=dict(max_relative_rmse=0.,max_abs_error=0.,min_cosine=1.,
                top1_mismatches=0,full_probe_rows=a.shape[0],greedy_mismatches=0)
    for i in range(0,a.shape[0],8):
        x,y=a[i:i+8].float(),b[i:i+8].float()
        err=x-y
        rmse=(err.square().mean(dim=1).sqrt()/x.square().mean(dim=1).sqrt().clamp_min(1e-8)).max().item()
        cosine=torch.nn.functional.cosine_similarity(x,y,dim=1).min().item()
        result["max_relative_rmse"]=max(result["max_relative_rmse"],rmse)
        result["max_abs_error"]=max(result["max_abs_error"],err.abs().max().item())
        result["min_cosine"]=min(result["min_cosine"],cosine)
        result["top1_mismatches"]+=int((x.argmax(-1)!=y.argmax(-1)).sum().item())
    for x,y in zip(ref["greedy"],cand["greedy"]):
        if x.shape!=y.shape:
            raise ValueError("Greedy probe shapes differ")
        result["greedy_mismatches"]+=int((x!=y).sum().item())
    result["passed"]=(result["top1_mismatches"]==0 and result["greedy_mismatches"]==0
                      and result["max_relative_rmse"]<=.01 and result["min_cosine"]>=.9999
                      and all(math.isfinite(result[k]) for k in
                              ("max_relative_rmse","max_abs_error","min_cosine")))
    return result


def run_chunked_ablation(torch,model,a,cases,q,persist):
    from isocline_infer.models.chunked_decode import FLAG,CAP
    from isocline_infer.engine.packed_metadata import COMPACT_FLAG
    HIGH_GRAPH_FLAG="ISOCLINE_INFER_HIGH_CONCURRENCY_GRAPH"
    compact=a.compact_ablation
    high_graph=getattr(a,"high_graph_ablation",False)
    if high_graph:
        # Compare the graph against the already-qualified compact eager
        # path, not against the slower historical metadata implementation.
        os.environ[COMPACT_FLAG]="1"
        os.environ["ISOCLINE_INFER_PADDED_GRAPH"]="0"
        os.environ["ISOCLINE_INFER_FUSED_GRAPH_METADATA"]="0"
        os.environ["ISOCLINE_INFER_REUSE_GRAPH_METADATA"]="1"
    flag=HIGH_GRAPH_FLAG if high_graph else COMPACT_FLAG if compact else FLAG
    name_candidate="high_graph" if high_graph else "compact" if compact else "chunked"
    q["experiment"]=name_candidate
    q["scope"]="matched eager synthetic KV ablation, same W8A8 model, fixed IDs; no HTTP or autoregressive quality claim"
    q["correctness_policy"]=("bitwise exact full-probe logits and all fixed-step greedy IDs" if compact or high_graph else
        "zero probe and fixed-step greedy mismatches; full-logit relative RMSE <=0.01, cosine >=0.9999")
    for b,c in cases:
        row=dict(batch=b,context_limit=c,sweeps=[])
        q["cases"].append(row)
        persist()
        for order in (("reference",name_candidate),(name_candidate,"reference")):
            probes={}
            sweep={"order":list(order)}
            row["sweeps"].append(sweep)
            for name in order:
                os.environ[flag]="1" if name==name_candidate else "0"
                probe={}
                try:
                    sweep[name]=gpu_case(torch,model,b,c,a.gpu_warmup,a.gpu_steps,probe_sink=probe)
                except Exception as exc:
                    sweep[name]=dict(status="error",error=repr(exc))
                    persist()
                    raise
                if sweep[name]["status"]=="ok":
                    probes[name]=probe
                persist()
            if len(probes)!=2:
                sweep["status"]="skipped_memory_budget"
                persist()
                continue
            ref,cand=sweep["reference"],sweep[name_candidate]
            parity=compare_probes(torch,probes["reference"],probes[name_candidate])
            sweep["parity"]=parity
            expected_builds=sum(b*(c-a.gpu_warmup-a.gpu_steps+j)>CAP
                                for j in range(a.gpu_warmup+a.gpu_steps+1))
            if high_graph:
                expected_builds=a.gpu_warmup+a.gpu_steps+1
                sweep["expected_graph_replays"]=expected_builds
                graph=cand.get("graph") or {}
                sweep["activation_ok"]=(ref.get("graph") is None and
                    graph.get("high_concurrency_enabled") is True and
                    graph.get("captures")==2 and graph.get("replays")==expected_builds and
                    graph.get("greedy_replays")==expected_builds-1 and graph.get("fallbacks")==0 and
                    graph.get("registry_size")==1 and
                    ref["packed_metadata"].get("compact_builds")==expected_builds and
                    cand["packed_metadata"].get("compact_builds")==expected_builds and
                    ref["packed_metadata"]["int64_values"]==cand["packed_metadata"]["int64_values"])
                parity["passed"]=parity["passed"] and parity["max_abs_error"]==0
            elif compact:
                expected_builds=a.gpu_warmup+a.gpu_steps+1
                sweep["expected_compact_builds"]=expected_builds
                sweep["activation_ok"]=(ref["packed_metadata"].get("compact_builds",0)==0 and
                    cand["packed_metadata"].get("compact_builds",0)==expected_builds and
                    cand["packed_metadata"]["int64_values"]<ref["packed_metadata"]["int64_values"] and
                    ref["chunked"]["host_builds"]==cand["chunked"]["host_builds"]==0)
                # Metadata-only changes must be bitwise exact; do not use
                # the looser experimental attention numerical threshold.
                parity["passed"]=parity["passed"] and parity["max_abs_error"]==0
                sweep["metadata_transfer_reduction"]=ref["packed_metadata"]["int64_values"]/cand["packed_metadata"]["int64_values"]
            else:
                sweep["expected_chunk_builds"]=expected_builds
                sweep["activation_ok"]=(ref["chunked"]["host_builds"]==0 and
                                        cand["chunked"]["host_builds"]==expected_builds)
            sweep["speedup"]=cand["executor_output_tps"]/ref["executor_output_tps"]
            sweep["status"]="ok"
            print(name_candidate.upper(),b,c,"speedup",round(sweep["speedup"],3),
                  "parity",parity,"activation",sweep["activation_ok"],flush=True)
            del probes
            persist()
        valid=[x for x in row["sweeps"] if x.get("status")=="ok"]
        row["correctness_qualified"]=(len(valid)==2 and all(x["parity"]["passed"] and x["activation_ok"]
                                               for x in valid))
        row["min_speedup"]=min((x["speedup"] for x in valid),default=None)
        row["speed_qualified"]=(row["correctness_qualified"]
                                and all(x.get("expected_graph_replays",x.get("expected_compact_builds",x.get("expected_chunk_builds",0)))>0 and x["speedup"]>1.05
                                        for x in valid))
        persist()



def run_chunked_trace(torch,model,a,cases,q,persist):
    from isocline_infer.models.chunked_decode import FLAG
    q["scope"]="same-input attention diagnostics; synthetic KV, return reference to model; NOT timings"
    q["chunk_alignment"]=a.chunk_alignment
    for b,c in cases:
        row=dict(batch=b,context_limit=c,layers=[])
        q["cases"].append(row)
        persist()
        ref,cand={},{}
        os.environ[FLAG]="0"
        row["reference"]=gpu_case(torch,model,b,c,a.gpu_warmup,a.gpu_steps,probe_sink=ref,probe_only=True)
        persist()
        os.environ[FLAG]="1"
        try:
            row["trace"]=gpu_case(torch,model,b,c,a.gpu_warmup,a.gpu_steps,probe_sink=cand,
                                  trace_rows=row["layers"],probe_only=True)
            if row["trace"]["status"]==row["reference"]["status"]=="ok":
                row["reference_return_parity"]=compare_probes(torch,ref,cand)
                row["all_layers_observed"]=len(row["layers"])==model.config.num_hidden_layers
                print("TRACE_SUMMARY",b,c,row["reference_return_parity"],flush=True)
        finally:
            os.environ[FLAG]="0"
            persist()


def run_gpu(a,cases,commit):
    from run_isocline_infer_v2 import plan,clean_environment
    from benchmarks.run_linux_tuned_w8a8 import overrides
    from benchmarks.profile_linux_smooth_w8a8 import load_profile_model
    from benchmarks.run_linux_fused_w8a8_ablation import runtime_probe
    settings=plan("small-fp16",model_path=a.model_path)["environment"]
    settings.update(overrides("tuned"))
    settings.update(ISOCLINE_INFER_W8A8_GRAPH_PLAN="",ISOCLINE_INFER_COLD_PREFILL_GRAPH="0",
                    ISOCLINE_INFER_BATCHED_GRAPH="1",ISOCLINE_INFER_PROFILE="0",ISOCLINE_INFER_CHUNKED_DECODE="0",ISOCLINE_INFER_COMPACT_DECODE_METADATA="0",
                    ISOCLINE_INFER_HIGH_CONCURRENCY_GRAPH="0",
                    ISOCLINE_INFER_CHUNKED_DECODE_ALIGNMENT=str(a.chunk_alignment))
    env=clean_environment(os.environ,settings)
    os.environ.clear()
    os.environ.update(env)
    import torch
    from isocline_infer.models.weight_loader import load_model
    from isocline_infer.kernels.preload import preload_cuda_extensions
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    runtime=runtime_probe()
    if tuple(torch.cuda.get_device_capability(0))!=(8,6):
        raise ValueError("SM86 target required")
    q=dict(complete=False,scope="real tuned smoothed W8A8 model, synthetic finite nonshared KV, no prefix or HTTP; stream span includes host submission gaps; >32 eager",
           runtime=runtime,model=str(a.model_path),commit=commit,warmup=a.gpu_warmup,steps=a.gpu_steps,cases=[])
    def persist(): save(a.output_dir/"gpu.json",q)
    persist()
    try:
        model=load_profile_model(torch,load_model,a.model_path)
        preload_cuda_extensions()
        cfg=model.config
        if (cfg.hidden_size,cfg.intermediate_size,cfg.num_hidden_layers,cfg.vocab_size,
            cfg.num_key_value_heads,cfg.head_dim)!=(896,4864,24,151936,2,64):
            raise ValueError("Unexpected 0.5B model geometry")
        q["calibration"]=model.w8a8_calibration
        with torch.inference_mode():
            if a.chunked_trace:
                run_chunked_trace(torch,model,a,cases,q,persist)
                q["complete"]=True
                return
            if a.chunked_ablation or a.compact_ablation or a.high_graph_ablation:
                run_chunked_ablation(torch,model,a,cases,q,persist)
                q["complete"]=True
                return
            for b,c in cases:
                try:
                    row=gpu_case(torch,model,b,c,a.gpu_warmup,a.gpu_steps)
                except Exception as e:
                    q["cases"].append(dict(batch=b,context_limit=c,status="error",error=repr(e)))
                    persist()
                    # A CUDA capture or execution error can invalidate the
                    # context. No silent fallback or continuation.
                    raise
                q["cases"].append(row)
                persist()
                if row["status"]!="ok":
                    print("GPU",b,c,row["status"],row["memory_budget"],flush=True)
        q["complete"]=True
    finally:
        persist()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-path",type=Path)
    p.add_argument("--output-dir",type=Path,required=True)
    p.add_argument("--phase",choices=("all","host","gpu"),default="all")
    p.add_argument("--cases",nargs="+")
    modes=p.add_mutually_exclusive_group()
    modes.add_argument("--chunked-ablation",action="store_true")
    modes.add_argument("--compact-ablation",action="store_true")
    modes.add_argument("--high-graph-ablation",action="store_true")
    p.add_argument("--chunk-alignment",type=int,choices=(1,2,8,16),default=1)
    modes.add_argument("--chunked-trace",action="store_true")
    p.add_argument("--host-warmup",type=int,default=1)
    p.add_argument("--host-steps",type=int,default=3)
    p.add_argument("--gpu-warmup",type=int,default=2)
    p.add_argument("--gpu-steps",type=int,default=4)
    a=p.parse_args()
    try:
        cases=parse_cases(a.cases)
    except ValueError as e:
        p.error(str(e))
    if (sys.platform!="linux" or a.output_dir.exists()
            or not 1<=a.host_warmup<=10 or not 1<=a.host_steps<=30
            or not 1<=a.gpu_warmup<=10 or not 1<=a.gpu_steps<=30
            or (a.phase!="host" and a.model_path is None)):
        p.error("Linux, fresh output, positive bounded repeats and model required")
    if (a.chunked_ablation or a.compact_ablation or a.chunked_trace or a.high_graph_ablation) and (
            a.phase!="gpu" or any(b<=32 for b,c in cases)):
        p.error("Ablation/trace requires --phase gpu and eager cases above C32")
    if (a.compact_ablation or a.high_graph_ablation) and any(b*c>65536 for b,c in cases):
        p.error("Compact/graph ablation requires existing vectorized cases <=65536 slots")
    if a.high_graph_ablation and any(c>512 for b,c in cases):
        p.error("High graph ablation is bounded to context <=512")
    if a.chunked_trace and any(b*(c-a.gpu_warmup-a.gpu_steps)<=65536 for b,c in cases):
        p.error("Trace requires chunked path at the initial full-logit probe")
    configure_linux_threading()
    if a.model_path:
        a.model_path=a.model_path.resolve(strict=True)
    commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    a.output_dir.mkdir(parents=True)
    if a.phase=="all":
        # Fresh child interpreters separate the host-only CPU measurement
        # from CUDA initialization and torch thread configuration.
        cmd=[sys.executable,"-u","-m","benchmarks.run_linux_scaling_preflight"]
        common=["--cases",*[f"{b}:{c}" for b,c in cases],
                "--host-warmup",str(a.host_warmup),"--host-steps",str(a.host_steps),
                "--gpu-warmup",str(a.gpu_warmup),"--gpu-steps",str(a.gpu_steps)]
        subprocess.check_call(cmd+common+["--phase","host","--output-dir",str(a.output_dir/"host")],cwd=ROOT)
        subprocess.check_call(cmd+common+["--phase","gpu","--model-path",str(a.model_path),
                                       "--output-dir",str(a.output_dir/"gpu")],cwd=ROOT)
    elif a.phase=="host":
        run_host(a,cases,commit)
    else:
        run_gpu(a,cases,commit)


if __name__=="__main__":
    main()
