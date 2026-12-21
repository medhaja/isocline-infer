"""FP16 direct-block eager executor AB/BA on model-generated KV.

Fixed teacher tokens, independently rebuilt physical histories, full-vocabulary
logit probe and greedy token parity on all warmup/measured steps. Timings include
allocation, metadata, model forward, argmax, synchronization and commit, not
prefill, HTTP, scheduling or transfer of output token IDs to host.
The gathered control uses compact metadata and bounded chunking when needed.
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

from benchmarks.benchmark_cross_engine import digest, save
from benchmarks.run_linux_fp16_comparison import ROOT, configure_linux_threading
from benchmarks.run_linux_attention_quality import text_windows, seed_histories, logit_metrics, summarize
from benchmarks.run_linux_scaling_preflight import pool_blocks, budget
from isocline_infer.models.block_table_decode import FLAG

CASES = ((64,256),(128,256),(256,256),(128,512),(256,512))


def parse_cases(values):
    cases = tuple(tuple(map(int,x.split(":"))) for x in values)
    if not cases or len(set(cases)) != len(cases) or any(x not in CASES for x in cases):
        raise ValueError("Expected unique measured block-table cases")
    return cases


def qualify(sweeps):
    if len(sweeps) != 2 or any(r.get("status") != "ok" for r in sweeps):
        return dict(correctness_qualified=False,speed_qualified=False)
    quality = all(r["quality"]["diagnostic_gate"] and r["greedy_mismatches"]==0 for r in sweeps)
    speeds = [r["speedup"] for r in sweeps]
    stable = all(math.isfinite(x) and x>0 for x in speeds) and max(speeds)/min(speeds)<=1.15
    return dict(correctness_qualified=quality, speed_qualified=quality and stable and min(speeds)>1.05,
                stable_speedup=stable,min_speedup=min(speeds),max_speedup=max(speeds))


def run_arm(torch, model, rows, b, c, warmup, steps, direct):
    from isocline_infer.engine.batch import BatchItem
    from isocline_infer.engine.batch_executor import BatchedModelExecutor
    from isocline_infer.models import w8a8_model, chunked_decode
    from benchmarks.run_linux_g32_mlp_model import release
    from benchmarks.run_gpu_roofline import gpu_snapshot

    os.environ[FLAG]="1" if direct else "0"
    torch.cuda.empty_cache()
    free,_=torch.cuda.mem_get_info()
    report=dict(direct=direct,memory_budget=budget(b,c,free,graph=False),gpu_before=gpu_snapshot())
    if not report["memory_budget"]["admitted"]:
        report["status"]="skipped_memory_budget"
        return report,None
    ex=None
    history=c-warmup-steps-1
    probe=None
    try:
        torch.cuda.reset_peak_memory_stats()
        w8a8_model.reset_stats()
        chunked_decode.reset_stats()
        ex=BatchedModelExecutor(model,num_blocks=pool_blocks(b,c),block_size=16)
        if ex.block_table_decode!=direct:
            raise RuntimeError("Unexpected block-table integration eligibility")
        states=seed_histories(torch,ex,rows,b,history)
        if ex.block_table_builds:
            raise RuntimeError("Direct decode activated during prefill")

        def items(logical):
            return [BatchItem(s,[rows[i%len(rows)][logical]],is_decode=True)
                    for i,s in enumerate(states)]

        logits=ex.execute_batch(items(history),greedy=False)
        if logits.shape!=(b,model.config.vocab_size) or not bool(torch.isfinite(logits).all()):
            raise RuntimeError("Invalid full-vocabulary logits")
        probe=logits.detach().cpu()
        del logits
        times,greedy=[],[]
        for step in range(warmup+steps):
            inputs=items(history+step+1)
            torch.cuda.synchronize()
            start=time.perf_counter()
            out=ex.execute_batch(inputs,greedy=True)
            elapsed=time.perf_counter()-start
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
        report.update(status="ok",history_start=history,median_ms=statistics.median(times),
                      samples_ms=times,executor_output_tps=b*steps*1000/sum(times),
                      greedy=greedy,packed_metadata=stats,block_table_builds=ex.block_table_builds,
                      peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                      peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
                      gpu_after=gpu_snapshot())
        return report,probe
    finally:
        if ex is not None:
            release(ex,list(ex.cache.requests.values()))
            del ex
        gc.collect()
        torch.cuda.empty_cache()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-path",type=Path,required=True)
    p.add_argument("--output-dir",type=Path,required=True)
    p.add_argument("--cases",nargs="+",default=[f"{b}:{c}" for b,c in CASES])
    p.add_argument("--sources",type=int,default=12)
    p.add_argument("--warmup",type=int,default=2)
    p.add_argument("--steps",type=int,default=8)
    a=p.parse_args()
    cases=parse_cases(a.cases)
    if a.output_dir.exists() or not 1<=a.sources<=12 or not 2<=a.warmup<=8 or not 4<=a.steps<=24:
        p.error("Fresh output; sources 1..12, warmup 2..8, steps 4..24 required")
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
    settings[FLAG]="0"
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
           sources=a.sources,warmup=a.warmup,steps=a.steps,cases=[])
    def persist(): save(a.output_dir/"ablation.json",q)
    persist()
    model=load_profile_model(torch,load_model,a.model_path)
    preload_cuda_extensions()
    if not eligible_model(model,torch):
        raise RuntimeError("Expected unquantized FP16 Qwen2.5-0.5B")
    tok=AutoTokenizer.from_pretrained(str(a.model_path),local_files_only=True)
    try:
        with torch.inference_mode():
            for b,c in cases:
                rows=text_windows(tok,c+1,a.sources)
                row=dict(batch=b,context=c,prompt_sha256=digest(rows),sweeps=[])
                q["cases"].append(row);persist()
                for order in ((False,True),(True,False)):
                    sweep=dict(order=list(order),status="started",arms={})
                    row["sweeps"].append(sweep);persist()
                    probes={}
                    for direct in order:
                        name="direct" if direct else "reference"
                        arm,probe=run_arm(torch,model,rows,b,c,a.warmup,a.steps,direct)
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
                    sweep.update(status="ok",quality=metrics,greedy_mismatches=mismatches,
                                 speedup=cand["executor_output_tps"]/ref["executor_output_tps"])
                    del probes
                    print("DIRECT_BLOCK",b,c,dict(reference_tps=ref["executor_output_tps"],
                          candidate_tps=cand["executor_output_tps"],speedup=sweep["speedup"],
                          quality_pass=metrics["diagnostic_gate"],greedy_mismatches=mismatches),flush=True)
                    persist()
                row.update(qualify(row["sweeps"]));persist()
                print("CASE",b,c,json.dumps({k:v for k,v in row.items() if k!="sweeps"}),flush=True)
            q["complete"]=True
    finally:
        persist()


if __name__=="__main__":
    main()
