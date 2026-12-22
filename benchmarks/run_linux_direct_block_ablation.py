"""FP16 direct-block eager executor AB/BA on model-generated KV.

Fixed teacher tokens, independently rebuilt physical histories, full-vocabulary
logit probe and greedy token parity on all warmup/measured steps. Timings include
allocation, metadata, model forward, argmax, synchronization and commit, not
prefill, HTTP, scheduling or transfer of output token IDs to host.
The gathered control uses compact metadata and bounded chunking when needed.
Graph mode compares the identical direct eager kernel to direct graph replay.
Margin mode is untimed and compares all teacher steps, including warmups.
Packed MLP mode compares the same direct graph with separate vs packed gate/up. 
"""
import argparse
from contextlib import ExitStack
import gc
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import time

from benchmarks.benchmark_cross_engine import digest, save
from benchmarks.run_linux_fp16_comparison import ROOT, configure_linux_threading
from benchmarks.run_linux_attention_quality import text_windows, seed_histories, logit_metrics, summarize
from benchmarks.run_linux_scaling_preflight import pool_blocks, budget
from isocline_infer.models.block_table_decode import FLAG, GRAPH_FLAG

CASES = ((64,256),(128,256),(256,256),(128,512),(256,512))


def parse_cases(values):
    cases = tuple(tuple(map(int,x.split(":"))) for x in values)
    if not cases or len(set(cases)) != len(cases) or any(x not in CASES for x in cases):
        raise ValueError("Expected unique measured block-table cases")
    return cases


def qualify(sweeps, *, exact=False):
    if len(sweeps) != 2 or any(r.get("status") != "ok" for r in sweeps):
        return dict(correctness_qualified=False,speed_qualified=False)
    quality = all(r["quality"]["diagnostic_gate"] and r["greedy_mismatches"]==0
                  and (not exact or r["quality"]["bitwise_exact"]) for r in sweeps)
    speeds = [r["speedup"] for r in sweeps]
    stable = all(math.isfinite(x) and x>0 for x in speeds) and max(speeds)/min(speeds)<=1.15
    return dict(correctness_qualified=quality, speed_qualified=quality and stable and min(speeds)>1.05,
                stable_speedup=stable,min_speedup=min(speeds),max_speedup=max(speeds))


def step_diagnostic(torch, logits, labels):
    """Full logits remain on GPU; record argmax, top-two margin, actual NLL."""
    data=[]
    for i in range(0,logits.shape[0],8):
        x=logits[i:i+8].float()
        if not bool(torch.isfinite(x).all()):
            raise RuntimeError("Nonfinite diagnostic logits")
        top=x.topk(2,dim=-1).values
        pred=x.argmax(dim=-1)
        target=torch.tensor(labels[i:i+8],device=x.device,dtype=torch.long)
        nll=torch.nn.functional.cross_entropy(x,target,reduction="none")
        data.extend(dict(token=int(t),margin=float(m),nll=float(n))
                    for t,m,n in zip(pred.tolist(),(top[:,0]-top[:,1]).tolist(),nll.tolist()))
    return data


def compare_margins(reference, candidate, sources):
    if not reference or len(reference)!=len(candidate) or sources<=0:
        raise ValueError("Invalid diagnostic trajectory")
    mismatches=[]
    r_nll,c_nll,count=0.,0.,0
    for step,(a,b) in enumerate(zip(reference,candidate)):
        if len(a)!=len(b) or len(a)<sources:
            raise ValueError("Invalid diagnostic rows")
        for i,(r,c) in enumerate(zip(a,b)):
            count+=1
            r_nll+=r["nll"];c_nll+=c["nll"]
            if r["token"]!=c["token"]:
                mismatches.append(dict(step=step,row=i,source=i%sources,
                    reference_token=r["token"],candidate_token=c["token"],
                    reference_margin=r["margin"],candidate_margin=c["margin"]))
    return dict(rows=count,mismatches=len(mismatches),
        distinct_source_steps=len({(m["step"],m["source"]) for m in mismatches}),
        max_reference_margin_on_mismatch=max((m["reference_margin"] for m in mismatches),default=None),
        max_candidate_margin_on_mismatch=max((m["candidate_margin"] for m in mismatches),default=None),
        reference_nll=r_nll/count,candidate_nll=c_nll/count,nll_delta=(c_nll-r_nll)/count,
        details=mismatches)


def run_arm(torch, model, rows, b, c, warmup, steps, direct, *, graph=False, diagnostic=False,
            packed_mlp=None, mlp_override=None, observe=None, graph_override=None):
    from isocline_infer.engine.batch import BatchItem
    from isocline_infer.engine.batch_executor import BatchedModelExecutor
    from isocline_infer.models import w8a8_model, chunked_decode
    from benchmarks.run_linux_g32_mlp_model import release
    from benchmarks.run_gpu_roofline import gpu_snapshot

    if mlp_override is not None and (not graph or not direct or packed_mlp is not None):
        raise ValueError("Experimental MLP override requires an isolated direct graph")
    if graph_override is not None and (not graph or not direct or diagnostic or mlp_override is not None or packed_mlp is not None):
        raise ValueError("Greedy graph override requires isolated direct graph timing")
    if observe is not None and not diagnostic:
        raise ValueError("Logit observer requires diagnostic mode")
    if packed_mlp is not None:
        from isocline_infer.models.packed_mlp import configure_packed_gate_up,activation_counts
        if not graph or not direct:
            raise ValueError("Packed MLP ablation requires direct graph")
        configure_packed_gate_up(model,False)
    os.environ[FLAG]="1" if direct else "0"
    os.environ[GRAPH_FLAG]="1" if graph else "0"
    os.environ["ISOCLINE_INFER_BATCHED_GRAPH"]="1" if graph else "0"
    os.environ["ISOCLINE_INFER_HIGH_CONCURRENCY_GRAPH"]="1" if graph else "0"
    torch.cuda.empty_cache()
    free,_=torch.cuda.mem_get_info()
    report=dict(direct=direct,graph=graph,diagnostic=diagnostic,packed_mlp=packed_mlp,
                memory_budget=budget(b,c,free,graph=False),gpu_before=gpu_snapshot())
    # No scratch allocation for exact-size direct graphs; reserve additional
    # headroom for the two independent full-logit and greedy capture pools.
    if graph:
        mem=report["memory_budget"]
        mem["headroom_mib"]+=512
        mem["admitted"]=mem["estimated_pool_peak_mib"]+mem["headroom_mib"]<=mem["free_before_mib"]
    if not report["memory_budget"]["admitted"]:
        report["status"]="skipped_memory_budget"
        return report,None
    ex=None
    history=c-warmup-steps-1
    probe=None
    stack=ExitStack()
    try:
        torch.cuda.reset_peak_memory_stats()
        w8a8_model.reset_stats()
        chunked_decode.reset_stats()
        ex=BatchedModelExecutor(model,num_blocks=pool_blocks(b,c),block_size=16)
        if ex.block_table_decode!=direct or bool(ex.decode_graphs)!=graph:
            raise RuntimeError("Unexpected block-table integration eligibility")
        if graph and not ex.decode_graphs.block_table_graph:
            raise RuntimeError("Unexpected block-table integration eligibility")
        states=seed_histories(torch,ex,rows,b,history)
        if ex.block_table_builds:
            raise RuntimeError("Direct decode activated during prefill")
        if packed_mlp is not None:
            if any(activation_counts(model)):
                raise RuntimeError("Packed MLP activated during baseline prefill")
            configure_packed_gate_up(model,packed_mlp)
        if mlp_override is not None:
            stack.enter_context(mlp_override)
        if graph_override is not None:
            stack.enter_context(graph_override(ex.decode_graphs))

        def labels(logical):
            return [rows[i%len(rows)][logical+1] for i in range(b)]

        def items(logical):
            return [BatchItem(s,[rows[i%len(rows)][logical]],is_decode=True)
                    for i,s in enumerate(states)]

        logits=ex.execute_batch(items(history),greedy=False)
        if logits.shape!=(b,model.config.vocab_size) or not bool(torch.isfinite(logits).all()):
            raise RuntimeError("Invalid full-vocabulary logits")
        probe=logits.detach().cpu()
        diagnostic_rows=[step_diagnostic(torch,logits,labels(history))] if diagnostic else []
        if observe is not None:
            observe(0,logits,labels(history))
        del logits
        times,greedy=[],[]
        for step in range(warmup+steps):
            inputs=items(history+step+1)
            torch.cuda.synchronize()
            start=time.perf_counter()
            out=ex.execute_batch(inputs,greedy=not diagnostic)
            elapsed=time.perf_counter()-start
            if diagnostic:
                if observe is not None:
                    observe(step+1,out,labels(history+step+1))
                diagnostic_rows.append(step_diagnostic(torch,out,labels(history+step+1)))
                out=out.argmax(dim=-1)
            if out.shape!=(b,) or elapsed<=0 or not math.isfinite(elapsed):
                raise RuntimeError("Invalid executor sample")
            greedy.append(out.detach().cpu().tolist())
            if step>=warmup:
                times.append(elapsed*1000)
        if any(s.length!=c for s in states):
            raise RuntimeError("Final logical history mismatch")
        expected=1+warmup+steps if direct else 0
        if ex.block_table_builds!=expected or w8a8_model.stats():
            raise RuntimeError("Unexpected direct or W8A8 activation count")
        # Every eligible direct build corresponds to one forward of all layers.
        stats=ex.memory_stats()["packed_batch_metadata"]
        graph_stats=ex.decode_graphs.stats() if graph else None
        if graph and (graph_stats["block_table_graph_replays"]!=expected
                or graph_stats["greedy_replays"]!=(0 if diagnostic else warmup+steps)
                or graph_stats["captures"]!=(1 if diagnostic else 2)
                or graph_stats["block_table_graph_updates"]!=expected-(1 if diagnostic else 2)
                or any(not key.endswith(":block") for key in graph_stats["keys"])):
            raise RuntimeError("Unexpected direct graph capture/replay counts")
        if packed_mlp is not None:
            calls=activation_counts(model)
            # Two captures, each with two warmup forwards and one capture.
            # Replay doesn't invoke Python. All 24 layers must dispatch.
            expected_calls=6 if packed_mlp else 0
            if calls!=[expected_calls]*24:
                raise RuntimeError(f"Unexpected packed gate/up host calls: {calls}")
            report["packed_mlp_calls_by_layer"]=calls
        report.update(status="ok",history_start=history,graph_stats=graph_stats,
                      median_ms=None if diagnostic else statistics.median(times),
                      samples_ms=None if diagnostic else times,
                      executor_output_tps=None if diagnostic else b*steps*1000/sum(times),
                      greedy=greedy,packed_metadata=stats,block_table_builds=ex.block_table_builds,
                      peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                      peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
                      gpu_after=gpu_snapshot())
        if diagnostic:
            report["diagnostic_rows"]=diagnostic_rows
        return report,probe
    finally:
        try:
            if ex is not None:
                try:
                    release(ex,list(ex.cache.requests.values()))
                finally:
                    del ex
        finally:
            stack.close()
            if packed_mlp is not None:
                configure_packed_gate_up(model,False)
            gc.collect()
            torch.cuda.empty_cache()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-path",type=Path,required=True)
    p.add_argument("--output-dir",type=Path,required=True)
    p.add_argument("--cases",nargs="+",default=[f"{b}:{c}" for b,c in CASES])
    p.add_argument("--mode",choices=("executor","graph","margin","packed_mlp"),default="executor")
    p.add_argument("--sources",type=int,default=12)
    p.add_argument("--warmup",type=int,default=2)
    p.add_argument("--steps",type=int,default=8)
    a=p.parse_args()
    cases=parse_cases(a.cases)
    if a.output_dir.exists() or not 1<=a.sources<=12 or not 2<=a.warmup<=8 or not 4<=a.steps<=24:
        p.error("Fresh output; sources 1..12, warmup 2..8, steps 4..24 required")
    if a.mode in ("graph","packed_mlp") and a.warmup+a.steps+1>16:
        p.error("Graph ablation requires all decode steps to stay within one block-count key")
    configure_linux_threading()
    from run_isocline_infer_v2 import plan,clean_environment
    from benchmarks.run_linux_tuned_w8a8 import overrides
    from benchmarks.profile_linux_smooth_w8a8 import load_profile_model
    from benchmarks.run_linux_fused_w8a8_ablation import runtime_probe
    settings=plan("small-fp16",model_path=a.model_path)["environment"]
    settings.update(overrides("tuned"))
    settings.update(ISOCLINE_INFER_BATCHED_GRAPH="0",ISOCLINE_INFER_PADDED_GRAPH="0",
                    ISOCLINE_INFER_HIGH_CONCURRENCY_GRAPH="0",ISOCLINE_INFER_FUSED_GRAPH_METADATA="0",
                    ISOCLINE_INFER_PACKED_BATCH_METADATA="1",ISOCLINE_INFER_COMPACT_DECODE_METADATA="1",
                    ISOCLINE_INFER_VECTORIZED_DECODE="1",ISOCLINE_INFER_CHUNKED_DECODE="1",
                    ISOCLINE_INFER_CHUNKED_DECODE_ALIGNMENT="1",ISOCLINE_INFER_COLD_PREFILL_GRAPH="0",
                    ISOCLINE_INFER_W8A8_MODE="off",ISOCLINE_INFER_W8A8_GRAPH_PLAN="",
                    ISOCLINE_INFER_EXPERIMENTAL_DECODE="off",ISOCLINE_INFER_ATTENTION_PRECISION="legacy",
                    ISOCLINE_INFER_PACKED_QKV="0",ISOCLINE_INFER_PROFILE="0")
    settings["ISOCLINE_INFER_REUSE_GRAPH_METADATA"]="1"
    settings["ISOCLINE_INFER_MAX_DECODE_GRAPHS"]="4"
    settings[FLAG]="0"; settings[GRAPH_FLAG]="0"
    env=clean_environment(os.environ,settings)
    os.environ.clear(); os.environ.update(env)
    import torch
    from transformers import AutoTokenizer
    from isocline_infer.models.weight_loader import load_model
    from isocline_infer.kernels.preload import preload_cuda_extensions
    from isocline_infer.models.block_table_decode import eligible_model
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0)!=(8,6):
        raise RuntimeError("SM86 CUDA required")
    a.output_dir.mkdir(parents=True)
    q=dict(complete=False,scope=__doc__,runtime=runtime_probe(),environment=settings,
           commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
           model=str(a.model_path),mode=a.mode,
           sources=a.sources,warmup=a.warmup,steps=a.steps,cases=[])
    def persist(): save(a.output_dir/"ablation.json",q)
    persist()
    model=load_profile_model(torch,load_model,a.model_path)
    preload_cuda_extensions()
    if not eligible_model(model,torch):
        raise RuntimeError("Expected unquantized FP16 Qwen2.5-0.5B")
    if a.mode=="packed_mlp":
        from isocline_infer.models.packed_mlp import prepare_packed_gate_up
        q["packed_layers"]=prepare_packed_gate_up(model)
        persist()
    tok=AutoTokenizer.from_pretrained(str(a.model_path),local_files_only=True)
    try:
        with torch.inference_mode():
            for b,c in cases:
                rows=text_windows(tok,c+1,a.sources)
                row=dict(batch=b,context=c,prompt_sha256=digest(rows),sweeps=[])
                q["cases"].append(row);persist()
                if a.mode=="packed_mlp":
                    from benchmarks.profile_linux_packed_mlp import profile
                    row["layer_profile"]=profile(torch,model,rows,b,c)
                    persist()
                orders=((False,True),) if a.mode=="margin" else ((False,True),(True,False))
                for order in orders:
                    sweep=dict(order=list(order),status="started",arms={})
                    row["sweeps"].append(sweep);persist()
                    probes={}
                    for candidate in order:
                        name="direct" if candidate else "reference"
                        direct=(candidate or a.mode in ("graph","packed_mlp"))
                        arm,probe=run_arm(torch,model,rows,b,c,a.warmup,a.steps,direct,
                                          graph=a.mode=="packed_mlp" or (a.mode=="graph" and candidate),
                                          diagnostic=a.mode=="margin",
                                          packed_mlp=candidate if a.mode=="packed_mlp" else None)
                        sweep["arms"][name]=arm
                        probes[name]=probe
                        persist()
                        if arm["status"]!="ok":
                            break
                    if any(x["status"]!="ok" for x in sweep["arms"].values()):
                        sweep["status"]="skipped_memory_budget"
                        persist()
                        break
                    ref,cand=sweep["arms"]["reference"],sweep["arms"]["direct"]
                    logical=c-a.warmup-a.steps-1
                    labels=torch.tensor([rows[i%len(rows)][logical+1] for i in range(b)],dtype=torch.long)
                    metrics=summarize([logit_metrics(torch,probes["reference"],probes["direct"],labels)])
                    mismatches=sum(x!=y for sa,sb in zip(ref["greedy"],cand["greedy"])
                                   for x,y in zip(sa,sb))
                    sweep.update(status="ok",quality=metrics,greedy_mismatches=mismatches)
                    if a.mode=="margin":
                        sweep["margin_diagnostic"]=compare_margins(ref["diagnostic_rows"],
                                                cand["diagnostic_rows"],a.sources)
                        summary={k:v for k,v in sweep["margin_diagnostic"].items() if k!="details"}
                        print("MARGIN",b,c,json.dumps(summary),flush=True)
                    else:
                        sweep["speedup"]=cand["executor_output_tps"]/ref["executor_output_tps"]
                        print("DIRECT_BLOCK",a.mode,b,c,dict(reference_tps=ref["executor_output_tps"],
                              candidate_tps=cand["executor_output_tps"],speedup=sweep["speedup"],
                              quality_pass=metrics["diagnostic_gate"],bitwise=metrics["bitwise_exact"],
                              greedy_mismatches=mismatches),flush=True)
                    del probes
                    persist()
                if a.mode!="margin":
                    row.update(qualify(row["sweeps"],exact=a.mode in ("graph","packed_mlp")))
                persist()
                print("CASE",b,c,json.dumps({k:v for k,v in row.items() if k!="sweeps"}),flush=True)
            q["complete"]=True
    finally:
        persist()


if __name__=="__main__":
    main()
