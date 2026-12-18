"""D128 raw attention and real INT4 model logits/timing on fixed histories."""
import argparse
import gc
import json
import os
from pathlib import Path
import statistics
import time

import torch


def configure_environment():
    # Freeze known routes before imports of modules that cache env flags.
    # Isolate this benchmark process, not the caller's PowerShell.
    for _key in tuple(os.environ):
        if _key.startswith("ISOCLINE_INFER_"):
            del os.environ[_key]
    os.environ.update(ISOCLINE_INFER_WEIGHT_QUANTIZATION="int4_stream",ISOCLINE_INFER_INT4_BACKEND="adaptive",
                      ISOCLINE_INFER_INT4_GROUP_SIZE="64",ISOCLINE_INFER_INT4_LOAD_ROWS="512",
                      ISOCLINE_INFER_KV_CACHE_DTYPE="fp16",ISOCLINE_INFER_ATTENTION_PRECISION="fp32",
                      ISOCLINE_INFER_PREFILL_ATTENTION="reference",ISOCLINE_INFER_BATCHED_GRAPH="1",
                      ISOCLINE_INFER_PADDED_GRAPH="1",ISOCLINE_INFER_REUSE_GRAPH_METADATA="1",
                      ISOCLINE_INFER_GRAPH_GREEDY="1",ISOCLINE_INFER_MAX_DECODE_GRAPHS="8",
                      ISOCLINE_INFER_GRAPH_MAX_CONTEXT="2048",ISOCLINE_INFER_LONG_GRAPH_MAX_BATCH="4",
                      ISOCLINE_INFER_MAX_CONTEXT_PADDING_RATIO="2.0",ISOCLINE_INFER_VECTORIZED_DECODE="1",
                      ISOCLINE_INFER_NATIVE_PAGED_ATTENTION="0",ISOCLINE_INFER_NATIVE_RMSNORM="0",
                      ISOCLINE_INFER_FUSED_RESIDUAL_RMSNORM="0",ISOCLINE_INFER_FUSED_SWIGLU="0",
                      ISOCLINE_INFER_NATIVE_PAGED_ATTENTION_D128="0")

MiB=2**20


def emit(**row):
    print(json.dumps(row,allow_nan=False),flush=True)


def write(path,data):
    Path(path).write_text(json.dumps(data,indent=2,allow_nan=False),encoding="utf-8")


def clean():
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()


def event_us(fn,n):
    for _ in range(10):fn()
    torch.cuda.synchronize()
    samples=[]
    for _ in range(3):
        begin,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        begin.record()
        for _ in range(n):fn()
        end.record();end.synchronize()
        samples.append(begin.elapsed_time(end)*1000/n)
    return statistics.median(samples)


@torch.inference_mode()
def microbench(n):
    from isocline_infer.config import ModelConfig
    from isocline_infer.memory.paged_cache import PagedKVCache
    from isocline_infer.models.paged_attention import vectorized_decode_attention
    from isocline_infer.kernels.native_paged_attention_d128 import load_extension
    ext=load_extension()
    rows=[]
    for heads,kv in ((12,2),(16,2)):
        cfg=ModelConfig(hidden_size=heads*128,num_attention_heads=heads,num_key_value_heads=kv,num_hidden_layers=1)
        cache=PagedKVCache(cfg,num_blocks=160,block_size=16)
        cache.keys.normal_();cache.values.normal_()
        for batch,width in ((1,64),(4,64),(1,512),(4,512),(1,1155),(4,1155),(1,2048),(4,2048)):
            q=torch.randn(batch,heads,128,device="cuda",dtype=torch.float16).transpose(0,1).unsqueeze(0)
            slots=torch.randint(0,160*16,(batch*width,),device="cuda")
            valid=torch.arange(width,device="cuda")[None,:]<torch.tensor(
                [max(1,width-i*max(1,width//(batch+1))) for i in range(batch)],device="cuda")[:,None]
            ref=lambda:vectorized_decode_attention(q,cache,0,(slots,valid))
            native=lambda:ext.forward(q,cache.keys[0],cache.values[0],slots,valid)
            reference,actual=ref().float(),native().float()
            finite=bool(torch.isfinite(reference).all() and torch.isfinite(actual).all())
            rel=float((actual-reference).norm()/reference.norm().clamp_min(1e-8)) if finite else None
            err=float((actual-reference).abs().max()) if finite else None
            passed=finite and rel<=.006 and err<=.004
            r_us=event_us(ref,n)
            n_us=event_us(native,n)
            row=dict(heads=heads,kv_heads=kv,batch=batch,width=width,finite=finite,
                     relative_rmse=rel,max_abs=err,passed=passed,reference_us=r_us,native_us=n_us,
                     speedup=r_us/n_us if passed else None)
            emit(stage="microbench",**row);rows.append(row)
        del cache
    clean()
    return rows


def logits_compare(reference,actual):
    """Compare identical token histories, one vocabulary row at a time."""
    if reference.shape!=actual.shape:raise RuntimeError("Unexpected logits shape")
    r=reference.float();a=actual.float()
    if not bool(torch.isfinite(r).all() and torch.isfinite(a).all()):
        return dict(finite=False,passed=False,max_relative_rmse=None,top1_agreement=None,
                    top5_overlap=None,first_mismatch=None)
    errors=(a-r).norm(dim=-1)/r.norm(dim=-1).clamp_min(1e-8)
    rv,ri=r.topk(5,dim=-1);ai=a.topk(5,dim=-1).indices
    equal=ri[...,0]==ai[...,0]
    overlap=(ri.unsqueeze(-1)==ai.unsqueeze(-2)).any(-1).float().mean()
    hit=(ai[...,0,None]==ri).any(-1).float().mean()
    mismatch=None
    bad=torch.nonzero(~equal)
    if bad.numel():
        step,row=bad[0].tolist()
        mismatch=dict(step=step,row=row,reference_token=int(ri[step,row,0]),
                      actual_token=int(ai[step,row,0]),
                      reference_top1_margin=float(rv[step,row,0]-rv[step,row,1]),
                      relative_rmse=float(errors[step,row]))
    rel=float(errors.max());agreement=float(equal.float().mean());ov=float(overlap)
    return dict(finite=True,max_relative_rmse=rel,top1_agreement=agreement,
                top5_overlap=ov,actual_top1_in_reference_top5=float(hit),
                first_mismatch=mismatch,
                passed=rel<=.02 and agreement==1.0 and ov>=.8)


@torch.inference_mode()
def trace(ex,prompts,steps,forced=None):
    """Fixed batch and fixed steps (EOS is not an early-stop in this diagnostic)."""
    from isocline_infer.engine.batch import BatchItem
    states=[ex.create_request("m8a_"+str(i)) for i in range(len(prompts))]
    logits=[];history=[];prefill_s=decode_s=0.
    captures=ex.decode_graphs.captures if ex.decode_graphs else 0
    replays=ex.decode_graphs.replays if ex.decode_graphs else 0
    from isocline_infer.models.native_decode import d128_dispatch_calls
    dispatch0=d128_dispatch_calls()
    torch.cuda.reset_peak_memory_stats()
    try:
        last={}
        for offset in range(0,max(map(len,prompts)),128):
            idx=[i for i,p in enumerate(prompts) if offset<len(p)]
            items=[BatchItem(states[i],prompts[i][offset:offset+128]) for i in idx]
            t=time.perf_counter()
            rows=ex.execute_batch(items,greedy=False)
            torch.cuda.synchronize()
            prefill_s+=time.perf_counter()-t
            if not bool(torch.isfinite(rows).all()):raise RuntimeError("Nonfinite prefill logits")
            for j,i in enumerate(idx):
                if offset+128>=len(prompts[i]):last[i]=rows[j].clone()
        out=torch.stack([last[i] for i in range(len(prompts))])
        for step in range(steps+1):
            if step:
                prev=forced[step-1] if forced is not None else history[-1]
                t=time.perf_counter()
                out=ex.execute_batch([BatchItem(s,[int(tok)]) for s,tok in zip(states,prev)],greedy=False)
                torch.cuda.synchronize()
                decode_s+=time.perf_counter()-t
            # Copy/check after the timed executor call; do not time CPU checks.
            detached=out.detach().float().cpu()
            if not bool(torch.isfinite(detached).all()):
                raise RuntimeError(f"Nonfinite logits at step {step}")
            logits.append(detached)
            history.append(detached.argmax(-1).tolist())
        for s,p in zip(states,prompts):
            assert s.length==len(p)+steps
        graph=ex.decode_graphs.stats() if ex.decode_graphs else None
        return torch.stack(logits),history,dict(prefill_s=prefill_s,decode_s=decode_s,
                    decode_tps=steps*len(prompts)/decode_s,
                    captures=(graph["captures"]-captures) if graph else 0,
                    replays=(graph["replays"]-replays) if graph else 0,
                    graph_keys=graph["keys"] if graph else [],
                    native_dispatch_calls=d128_dispatch_calls()-dispatch0,
                    peak_allocated_mib=torch.cuda.max_memory_allocated()/MiB,
                    peak_reserved_mib=torch.cuda.max_memory_reserved()/MiB)
    finally:
        for s in states:ex.release_request(s)
        ex.clear_prefix_cache();ex.cache.allocator.check_invariants()
        assert ex.cache.allocator.num_free==ex.cache.num_blocks and not ex.cache.requests


def model_cases(tokenizer):
    from benchmarks.benchmark_long_graph_serving_m7b import prompt
    long=[list(tokenizer.encode_chat([{"role":"user","content":prompt("long_c4",i)}])) for i in range(4)]
    short=[list(tokenizer.encode_chat([{"role":"user","content":prompt("short_c1",i)}])) for i in range(4)]
    assert all(1024<len(p)<=1400 for p in long)
    return {"short_b1":short[:1],"short_b4":short,"long_b1":long[:1],"long_b4":long}


def run_model(path,a):
    from isocline_infer.models.weight_loader import load_model
    from isocline_infer.models.tokenizer import Tokenizer
    from isocline_infer.models.native_decode import initialize_native_paged_attention_d128
    from isocline_infer.models.int4_native_model import NativeInt4Linear
    from isocline_infer.engine.batch_executor import BatchedModelExecutor
    initialize_native_paged_attention_d128()
    model=load_model(path,weight_quantization="int4_stream")
    if model.config.head_dim!=128:raise RuntimeError("Expected head_dim=128")
    if sum(isinstance(m,NativeInt4Linear) for m in model.modules())!=7*model.config.num_hidden_layers:
        raise RuntimeError("Native INT4 model not fully active")
    cases=model_cases(Tokenizer(path))
    refs={};results={}
    # Reference and native use exactly the same FP32 precision and graph width.
    # Separate registries prevent replaying captures from a different backend.
    for mode in ("reference_graph","native_graph","reference_eager"):
        os.environ["ISOCLINE_INFER_NATIVE_PAGED_ATTENTION_D128"]="1" if mode=="native_graph" else "0"
        os.environ["ISOCLINE_INFER_BATCHED_GRAPH"]="0" if mode=="reference_eager" else "1"
        ex=BatchedModelExecutor(model,num_blocks=384,block_size=16)
        run_cases=cases if mode!="reference_eager" else {"long_b4":cases["long_b4"]}
        for name,prompts in run_cases.items():
            if sum((len(p)+a.steps+15)//16 for p in prompts)>ex.cache.num_blocks:
                raise RuntimeError("Insufficient cache blocks")
            forced=refs[name][1] if name in refs else None
            warm_logits,warm_hist,warm_stats=trace(ex,prompts,a.steps,forced)
            if mode=="reference_graph":
                refs[name]=(warm_logits,warm_hist)
                forced=warm_hist
            reference=refs[name][0]
            warm_quality=logits_compare(reference,warm_logits)
            trials=[]
            for _ in range(a.repeats if mode!="reference_eager" else 1):
                actual,hist,stats=trace(ex,prompts,a.steps,forced)
                quality=logits_compare(reference,actual)
                match=hist==forced
                if mode!="reference_eager" and (stats["captures"]!=0 or stats["replays"]!=a.steps):
                    raise RuntimeError(f"Unexpected graph timing state: {stats}")
                trials.append(dict(**stats,quality=quality,exact_greedy_tokens=match))
                emit(stage="model_trial",model=path,case=name,mode=mode,**trials[-1])
            row=dict(prompt_lengths=list(map(len,prompts)),warmup=warm_stats,
                     warmup_quality=warm_quality,trials=trials,
                     median_decode_tps=statistics.median(r["decode_tps"] for r in trials),
                     passed=warm_quality["passed"] and all(r["quality"]["passed"] and r["exact_greedy_tokens"] for r in trials))
            if mode=="native_graph":
                if warm_stats["native_dispatch_calls"]<=0:raise RuntimeError("D128 not dispatched during capture")
                base=results[name]["reference_graph"]
                row["speedup"]=row["median_decode_tps"]/base["median_decode_tps"] if row["passed"] and base["passed"] else None
            results.setdefault(name,{})[mode]=row
            emit(stage="model_comparison",model=path,case=name,mode=mode,passed=row["passed"],
                 median_decode_tps=row["median_decode_tps"],speedup=row.get("speedup"))
        del ex
        clean()
    del model
    clean()
    return results


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models",nargs="+",default=["models/qwen-1.5b","models/qwen-3b"])
    p.add_argument("--profile",default="int4_dispatch_sm86_g64.json")
    p.add_argument("--output",default="v2_m8a_summary.json")
    p.add_argument("--steps",type=int,default=8)
    p.add_argument("--repeats",type=int,choices=(1,2,3),default=2)
    p.add_argument("--micro-iters",type=int,default=100)
    p.add_argument("--micro-only",action="store_true")
    a=p.parse_args()
    configure_environment()
    if not torch.cuda.is_available():raise RuntimeError("CUDA required")
    if not 2<=a.steps<=32 or a.micro_iters<10:p.error("Invalid benchmark counts")
    if not a.micro_only and not Path(a.profile).is_file():p.error("Missing validated INT4 profile")
    os.environ["ISOCLINE_INFER_INT4_DISPATCH_PROFILE"]=str(Path(a.profile).resolve())
    torch.backends.cuda.matmul.allow_tf32=False
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.manual_seed(128)
    report=dict(schema=1,gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
                precision="fp32",head_dim=128,steps=a.steps,microbench=[],models={},complete=False)
    try:
        report["microbench"]=microbench(a.micro_iters)
        report["micro_pass"]=all(r["passed"] for r in report["microbench"])
        write(a.output,report)
        if not report["micro_pass"]:raise RuntimeError("Raw kernel correctness gate failed")
        if not a.micro_only:
            for path in a.models:
                report["models"][path]=run_model(path,a)
                write(a.output,report)
        report["complete"]=True
        report["model_native_pass"]=bool(report["models"]) and all(
            modes["native_graph"]["passed"] and modes["reference_graph"]["passed"]
            for cases in report["models"].values() for modes in cases.values())
        emit(stage="final",micro_pass=report["micro_pass"],model_native_pass=report["model_native_pass"])
    finally:
        write(a.output,report)
    print("M8A D128 NATIVE ATTENTION VALIDATION COMPLETE",flush=True)


if __name__=="__main__":main()
