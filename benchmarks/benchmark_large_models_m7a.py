"""Streaming W4A16 load equivalence, larger-model checks and packed generation."""
import argparse
from dataclasses import asdict
import gc
import hashlib
import json
import os
from pathlib import Path
import statistics
import time
from unittest.mock import patch

import torch

MiB=1024**2

def emit(**row):print(json.dumps(row,allow_nan=False),flush=True)


def clean():
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()


def memory():
    free,total=torch.cuda.mem_get_info()
    return dict(allocated_mib=torch.cuda.memory_allocated()/MiB,reserved_mib=torch.cuda.memory_reserved()/MiB,
                peak_allocated_mib=torch.cuda.max_memory_allocated()/MiB,
                peak_reserved_mib=torch.cuda.max_memory_reserved()/MiB,
                driver_free_mib=free/MiB,driver_total_mib=total/MiB)


def storage_bytes(model):
    seen=set();size=0
    for t in list(model.parameters())+list(model.buffers()):
        s=t.untyped_storage()
        key=(str(t.device),s.data_ptr())
        if key not in seen:
            seen.add(key);size+=s.nbytes()
    return size


def digest(model):
    h=hashlib.sha256()
    for name,t in sorted(model.state_dict().items()):
        h.update(name.encode())
        h.update(str(t.dtype).encode());h.update(str(tuple(t.shape)).encode())
        h.update(t.detach().contiguous().cpu().numpy().tobytes())
    return h.hexdigest()


def load(path,mode):
    from isocline_infer.models.weight_loader import load_model
    clean();before=memory()
    torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    model=load_model(path,weight_quantization=mode)
    torch.cuda.synchronize()
    elapsed=time.perf_counter()-start
    stats=dict(stage="load",model=str(path),mode=mode,seconds=elapsed,
               persistent_model_mib=storage_bytes(model)/MiB,
               initial=before,after=memory(),layers=model.config.num_hidden_layers,
               heads=model.config.num_attention_heads,head_dim=model.config.head_dim,
               kv_heads=model.config.num_key_value_heads)
    emit(**stats)
    return model,stats


@torch.inference_mode()
def native_quality(model,tok):
    # Compare actual native kernels with the IDENTICAL packed buffers
    # interpreted by reference Int4Linear. No second model or requantization.
    from isocline_infer.models.int4_quantization import Int4Linear
    from isocline_infer.models.int4_native_model import NativeInt4Linear
    counts=sum(isinstance(m,NativeInt4Linear) for m in model.modules())
    samples=[]
    for prompt in ("What is the capital of Karnataka?","Explain continuous batching in one sentence."):
        ids=torch.tensor([tok.encode_chat([{"role":"user","content":prompt}])],device="cuda")
        with patch.object(NativeInt4Linear,"forward",Int4Linear.forward):
            ref=model(ids,last_token_only=True).float()
        actual=model(ids,last_token_only=True).float()
        finite=bool(torch.isfinite(actual).all())
        rel=float((actual-ref).norm()/ref.norm().clamp_min(1e-8)) if finite else None
        greedy=bool(torch.equal(ref.argmax(-1),actual.argmax(-1)))
        overlap=float((ref.topk(5).indices.unsqueeze(-1)==actual.topk(5).indices.unsqueeze(-2)).any(-1).float().mean())
        samples.append(dict(prompt=prompt,finite=finite,relative_rmse=rel,top1_equal=greedy,top5_overlap=overlap,
                            passed=finite and rel<=.02 and greedy and overlap>=.8))
    return dict(native_modules=counts,samples=samples,
                passed=counts==7*model.config.num_hidden_layers and all(s["passed"] for s in samples))


PROMPTS=["Explain why the sky appears blue in two sentences.",
         "Write a Python function that returns the factorial of an integer.",
         "What is the difference between RAM and persistent storage?",
         "Describe three benefits of unit testing."]
LONG=("A paged cache uses fixed blocks and a scheduler admits requests when resources are available. "
      "Memory should be reused safely across unrelated sequences. ")*160


@torch.inference_mode()
def generate(ex,prompts,tok,max_new,chunk):
    from isocline_infer.engine.batch import BatchItem
    states=[ex.create_request(f"r{i}") for i in range(len(prompts))]
    out=[[] for p in prompts];pending={}
    start=time.perf_counter()
    try:
        for offset in range(0,max(map(len,prompts)),chunk):
            indices=[i for i,p in enumerate(prompts) if offset<len(p)]
            items=[BatchItem(states[i],prompts[i][offset:offset+chunk]) for i in indices]
            rows=ex.execute_batch(items,greedy=True).tolist()
            for i,t in zip(indices,rows):
                if offset+chunk>=len(prompts[i]):pending[i]=int(t)
        torch.cuda.synchronize()
        prefill=time.perf_counter()-start
        for i in range(len(states)):out[i].append(pending[i])
        active=[i for i in range(len(states)) if pending[i] not in tok.stop_token_ids and max_new>1]
        td=time.perf_counter()
        while active:
            rows=ex.execute_batch([BatchItem(states[i],[out[i][-1]]) for i in active],greedy=True).tolist()
            for i,t in zip(active,rows):out[i].append(int(t))
            active=[i for i in active if len(out[i])<max_new and out[i][-1] not in tok.stop_token_ids]
        torch.cuda.synchronize()
        decode=time.perf_counter()-td
        total=time.perf_counter()-start
        assert all(s.length==len(p)+len(o)-1 for s,p,o in zip(states,prompts,out))
        n=sum(map(len,out));decoded=n-len(out)
        return dict(prefill_s=prefill,decode_s=decode,total_s=total,generated_tokens=n,
                    prompt_tps=sum(map(len,prompts))/prefill,
                    decode_tps=decoded/decode if decoded else None,aggregate_tps=n/total,
                    results=[dict(tokens=o,text=tok.decode(o)) for o in out])
    finally:
        for s in states:ex.release_request(s)
        ex.clear_prefix_cache();ex.cache.allocator.check_invariants()
        assert not ex.cache.requests and ex.cache.allocator.num_free==ex.cache.num_blocks


def bench_model(model,path,args):
    from isocline_infer.models.tokenizer import Tokenizer
    from isocline_infer.engine.batch_executor import BatchedModelExecutor
    from isocline_infer.memory.large_model_budget import plan_fp16_blocks
    tok=Tokenizer(path)
    quality=native_quality(model,tok)
    emit(stage="native_quality",model=str(path),**quality)
    if not quality["passed"]:
        print("QUALITY GATE FAILED: native vs same packed reference; timing not credited",flush=True)
    clean()
    free,_=torch.cuda.mem_get_info()
    plan=plan_fp16_blocks(model.config,free,target_tokens=args.cache_tokens,
                          minimum_tokens=1200,reserve_mib=args.reserve_mib)
    emit(stage="cache_budget",model=str(path),**asdict(plan))
    os.environ["ISOCLINE_INFER_BATCHED_GRAPH"]="1"
    ex=BatchedModelExecutor(model,num_blocks=plan.num_blocks,block_size=16)
    short=[list(tok.encode_chat([{"role":"user","content":p}])) for p in PROMPTS]
    long=list(tok.encode_chat([{"role":"user","content":LONG}]))[:1024]
    assert len(long)==1024
    rows=[]
    for name,prompts in [("short_b1",short[:1]),("short_b4",short),("long_b1",[long])]:
        # Packed prefill chunks preserve full per-request histories.
        assert sum((len(p)+args.max_new_tokens+15)//16 for p in prompts)<=plan.num_blocks
        warm=generate(ex,prompts,tok,args.max_new_tokens,128)
        trials=[]
        for _ in range(args.repeats):
            c0=ex.decode_graphs.captures if ex.decode_graphs else 0
            r0=ex.decode_graphs.replays if ex.decode_graphs else 0
            torch.cuda.reset_peak_memory_stats()
            row=generate(ex,prompts,tok,args.max_new_tokens,128)
            row["graph_captures"]=(ex.decode_graphs.captures-c0) if ex.decode_graphs else 0
            row["graph_replays"]=(ex.decode_graphs.replays-r0) if ex.decode_graphs else 0
            row["memory"]=memory()
            row["repeat_token_parity"]=(row["results"]==warm["results"])
            trials.append(row)
        speed=[r["decode_tps"] for r in trials if r["decode_tps"] is not None]
        warmed=all(r["graph_captures"]==0 for r in trials)
        parity=all(r["repeat_token_parity"] for r in trials)
        row=dict(stage="generation",model=str(path),workload=name,
                 prompt_lengths=list(map(len,prompts)),cache_pool_mib=ex.cache.memory_mib,
                 median_prompt_tps=statistics.median(r["prompt_tps"] for r in trials),
                 median_decode_tps=statistics.median(speed) if speed else None,
                 median_aggregate_tps=statistics.median(r["aggregate_tps"] for r in trials),
                 no_timed_capture=warmed,repeat_token_parity=parity,
                 quality_gate_pass=quality["passed"] and parity and warmed,trials=trials)
        emit(**row);rows.append(row)
    del ex;clean()
    return dict(native_quality=quality,cache_budget=asdict(plan),generation=rows)


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline",default="models/qwen-0.5b")
    p.add_argument("--models",nargs="+",default=["models/qwen-1.5b","models/qwen-3b"])
    p.add_argument("--repeats",type=int,default=2)
    p.add_argument("--max-new-tokens",type=int,default=16)
    p.add_argument("--cache-tokens",type=int,default=4096)
    p.add_argument("--reserve-mib",type=int,default=768)
    p.add_argument("--output",default="v2_m7a_summary.json")
    a=p.parse_args()
    if not 1<=a.repeats<=5 or not 2<=a.max_new_tokens<=64 or a.cache_tokens<1200:
        p.error("Invalid benchmark settings")
    os.environ.update(ISOCLINE_INFER_INT4_BACKEND="adaptive",ISOCLINE_INFER_INT4_GROUP_SIZE="64",
                      ISOCLINE_INFER_INT4_LOAD_ROWS="512",ISOCLINE_INFER_KV_CACHE_DTYPE="fp16",
                      ISOCLINE_INFER_PREFILL_ATTENTION="reference",ISOCLINE_INFER_BATCHED_GRAPH="0",
                      ISOCLINE_INFER_PADDED_GRAPH="1",ISOCLINE_INFER_GRAPH_GREEDY="1",
                      ISOCLINE_INFER_REUSE_GRAPH_METADATA="1",ISOCLINE_INFER_MAX_DECODE_GRAPHS="6",
                      ISOCLINE_INFER_VECTORIZED_DECODE="1",ISOCLINE_INFER_NATIVE_PAGED_ATTENTION="0",
                      ISOCLINE_INFER_NATIVE_RMSNORM="0",ISOCLINE_INFER_FUSED_RESIDUAL_RMSNORM="0",
                      ISOCLINE_INFER_FUSED_SWIGLU="0")
    if not torch.cuda.is_available():raise RuntimeError("CUDA required")
    # Existing 0.5B can fit unquantized; compare exact packed state hashes
    # under the former and streaming load routes without retaining both.
    old,oldstats=load(a.baseline,"int4");oldhash=digest(old)
    del old;clean()
    new,newstats=load(a.baseline,"int4_stream");newhash=digest(new)
    parity=oldhash==newhash
    check=dict(stage="load_parity",exact_state_sha256=parity,legacy_sha256=oldhash,
               streaming_sha256=newhash,legacy=oldstats,streaming=newstats)
    emit(**check)
    del new;clean()
    if not parity:raise RuntimeError("Streaming load differs from legacy quantization")
    report=dict(schema=1,gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
                settings=vars(a),load_parity=check,models=[])
    for path in a.models:
        model,stats=load(path,"int4_stream")
        row=dict(path=path,load=stats,**bench_model(model,path,a))
        report["models"].append(row)
        # Persist completed measurements incrementally.
        Path(a.output).write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
        del model;clean()
    report["all_quality_pass"]=all(r["native_quality"]["passed"] and
        all(x["quality_gate_pass"] for x in r["generation"]) for r in report["models"])
    Path(a.output).write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    emit(stage="final",all_quality_pass=report["all_quality_pass"],models=len(report["models"]))
    print("M7A LARGE MODEL VALIDATION COMPLETE",flush=True)


if __name__=="__main__":main()
