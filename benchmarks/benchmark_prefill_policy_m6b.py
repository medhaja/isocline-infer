"""M6B rectangular SDPA, actual kernel evidence and model quality A/B."""
import argparse
import gc
import json
import os
import statistics
import time
from pathlib import Path

import torch

from isocline_infer.models.prefill_attention import prefill_attention
from isocline_infer.models.prefill_policy import suffix_attention, policy_stats, reset_policy_stats


def emit(**row):
    print(json.dumps(row,allow_nan=False),flush=True)


def measure(fn,repeats):
    reset_policy_stats()
    fn()
    torch.cuda.synchronize()
    warm=policy_stats()
    reset_policy_stats()
    times=[];peaks=[];result=None
    for _ in range(repeats):
        result=None
        torch.cuda.synchronize()
        before=torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        t=time.perf_counter()
        result=fn()
        torch.cuda.synchronize()
        times.append((time.perf_counter()-t)*1000)
        peaks.append((torch.cuda.max_memory_allocated()-before)/2**20)
    return result,dict(ms=statistics.median(times),samples_ms=times,
                       peak_extra_mib=max(peaks),stats=policy_stats(),warmup=warm)


def quality(a,b):
    a,b=a.float(),b.float()
    finite=bool(torch.isfinite(b).all().item())
    if not finite:return dict(finite=False,relative_rmse=None,max_abs=None)
    return dict(finite=True,relative_rmse=float((b-a).norm()/a.norm().clamp_min(1e-8)),
                max_abs=float((b-a).abs().max()))


def profile_operator(fn):
    # CPU-side ATen operator names identify dispatched SDPA implementations
    # without GPU profiler/cupti dependencies. Not included in timing.
    try:
        from torch.profiler import profile, ProfilerActivity
        with profile(activities=[ProfilerActivity.CPU]) as prof:
            fn()
            torch.cuda.synchronize()
        ops=sorted({e.key for e in prof.key_averages() if any(
            x in e.key.lower() for x in ("flash_attention","scaled_dot_product","efficient_attention","cudnn_attention"))})
        return dict(ops=ops,flash_confirmed=any("flash_attention" in s for s in ops),
                    profiler_error=None)
    except (ImportError,RuntimeError) as e:
        return dict(ops=[],flash_confirmed=None,profiler_error=str(e)[:500])


@torch.inference_mode()
def micro(repeats):
    rows=[]
    for q_len,k_len in [(32,65),(128,641),(128,2048),(256,4093),(512,4096)]:
        torch.manual_seed(711)
        q=torch.randn(1,q_len,14,64,device="cuda",dtype=torch.float16).transpose(1,2)
        k=torch.randn(1,k_len,2,64,device="cuda",dtype=torch.float16).transpose(1,2)
        v=torch.randn_like(k)
        reset_policy_stats(clear_choices=True)
        ref,base=measure(lambda:prefill_attention(q,k,v,mode="reference"),repeats)
        for arm,fn in [
            ("m6a",lambda:prefill_attention(q,k,v,mode="auto")),
            ("suffix",lambda:suffix_attention(q,k,v)),
        ]:
            actual,metrics=measure(fn,repeats)
            qual=quality(ref,actual)
            passed=qual["finite"] and qual["relative_rmse"]<=.01
            evidence=profile_operator(fn)
            row=dict(stage="micro",q=q_len,k=k_len,arm=arm,reference=base,candidate=metrics,
                     operator=evidence,quality=qual,quality_pass=passed,
                     speedup=base["ms"]/metrics["ms"] if passed else None,
                     peak_reduction_mib=base["peak_extra_mib"]-metrics["peak_extra_mib"])
            emit(**row);rows.append(row)
            del actual
        del q,k,v,ref
        torch.cuda.empty_cache()
    return rows


@torch.inference_mode()
def model_bench(a):
    from isocline_infer.server.config import ServerConfig
    from isocline_infer.models.weight_loader import load_model
    from isocline_infer.models.tokenizer import Tokenizer
    from isocline_infer.engine.batch_executor import BatchedModelExecutor
    from isocline_infer.engine.batch import BatchItem
    cfg=ServerConfig()
    path=a.model or cfg.model_path
    model=load_model(path,weight_quantization="fp16").eval()
    tok=Tokenizer(path)
    familiar=("Paged attention manages the key and value cache in blocks. "
              "A continuous scheduler processes requests independently. "
              "Explain why causal masks must preserve the earlier context. ")*300
    holdout=("The workshop inventory contains copper bolts, timber, and spare wheels. "
             "Summarize the differences between stock transfers and customer orders. "
             "Identify discrepancies without inventing any missing information. ")*300
    prompts={name:list(tok.encode_chat([{"role":"user","content":s}]))
             for name,s in [("m6a",familiar),("holdout",holdout)]}
    rows=[]
    for kv in a.kv:
        os.environ["ISOCLINE_INFER_KV_CACHE_DTYPE"]=kv
        ex=BatchedModelExecutor(model,num_blocks=272,block_size=16)
        for workload,length,chunk in [
            ("m6a",2048,2048),("m6a",2048,128),
            ("m6a",4096,128),("holdout",1536,192),
        ]:
            prompt=prompts[workload][:length]
            assert len(prompt)==length
            def run(mode,decode=False):
                os.environ["ISOCLINE_INFER_PREFILL_ATTENTION"]=mode
                state=ex.create_request("p")
                checkpoints=[];tokens=[]
                try:
                    for start in range(0,length,chunk):
                        logits=ex.execute_batch([BatchItem(state,prompt[start:start+chunk])])
                        checkpoints.append(logits.float().clone())
                    assert state.length==length
                    if decode:
                        for _ in range(8):
                            t=int(logits.argmax(-1).item())
                            tokens.append(t)
                            logits=ex.execute_batch([BatchItem(state,[t])])
                    return torch.cat(checkpoints,dim=0),tokens
                finally:
                    ex.release_request(state);ex.clear_prefix_cache()
                    ex.cache.allocator.check_invariants()
                    assert ex.cache.allocator.num_free==272
            reset_policy_stats(clear_choices=True)
            (ref,_),base=measure(lambda:run("reference"),a.repeats)
            _,ref_tokens=run("reference",decode=True)
            # Guarded is the release candidate. Suffix on compressed KV is
            # diagnostic only, even if a specific workload passes.
            arms=["guarded"] if kv=="fp16" else ["guarded","suffix"]
            for arm in arms:
                (actual,_),metrics=measure(lambda:run(arm),a.repeats)
                _,tokens=run(arm,decode=True)
                qual=quality(ref,actual)
                greedy=bool(torch.equal(ref.argmax(-1),actual.argmax(-1)))
                exact_logits=bool(torch.equal(ref,actual))
                top5_ref=ref.topk(5,-1).indices
                top5_other=actual.topk(5,-1).indices
                overlap=float((top5_ref.unsqueeze(-1)==top5_other.unsqueeze(-2)).any(-1).float().mean())
                parity=tokens==ref_tokens
                passed=qual["finite"] and qual["relative_rmse"]<=.02 and greedy and overlap>=.95 and parity
                if arm=="guarded" and kv!="fp16":
                    passed=passed and exact_logits
                    paths=metrics["stats"]["paths"]
                    passed=passed and set(paths)=={"guarded_cache_reference"}
                row=dict(stage="model",kv=kv,workload=workload,length=length,chunk=chunk,
                         arm=arm,pool_mib=ex.cache.memory_mib,reference=base,candidate=metrics,
                         quality=qual,exact_logits=exact_logits,all_checkpoint_top1_equal=greedy,
                         mean_top5_overlap=overlap,greedy_decode_parity=parity,
                         reference_tokens=ref_tokens,candidate_tokens=tokens,quality_pass=passed,
                         speedup=base["ms"]/metrics["ms"] if passed else None,
                         peak_reduction_mib=base["peak_extra_mib"]-metrics["peak_extra_mib"])
                emit(**row);rows.append(row)
                del actual
            del ref
        del ex;gc.collect();torch.cuda.empty_cache()
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repeats",type=int,default=2)
    p.add_argument("--kv",nargs="+",default=["fp16","k8g8_v4a16"],choices=["fp16","int8_g32","k8g8_v4a16"])
    p.add_argument("--model",default=None)
    p.add_argument("--micro-only",action="store_true")
    p.add_argument("--output",default="v2_m6b_summary.json")
    a=p.parse_args()
    if not 1<=a.repeats<=10:p.error("repeats must be 1..10")
    os.environ.update(ISOCLINE_INFER_BATCHED_GRAPH="0",ISOCLINE_INFER_VECTORIZED_DECODE="1",
                      ISOCLINE_INFER_INT8_KV_DECODE="native",ISOCLINE_INFER_MIXED_KV_DECODE="native")
    if not torch.cuda.is_available():raise RuntimeError("CUDA required")
    emit(stage="device",gpu=torch.cuda.get_device_name(),torch=str(torch.__version__))
    m=micro(a.repeats)
    r=[] if a.micro_only else model_bench(a)
    report=dict(schema=1,gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
                config=vars(a),micro=m,model=r,
                micro_quality_pass=all(x["quality_pass"] for x in m),
                guarded_quality_pass=(all(x["quality_pass"] for x in r if x["arm"]=="guarded") if r else None),
                diagnostic_quality_pass=(all(x["quality_pass"] for x in r if x["arm"]=="suffix") if any(x["arm"]=="suffix" for x in r) else None))
    Path(a.output).write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    emit(stage="final",**{k:report[k] for k in ("micro_quality_pass","guarded_quality_pass","diagnostic_quality_pass")})
    print("M6B PREFILL POLICY BENCHMARK COMPLETE",flush=True)


if __name__=="__main__":main()
