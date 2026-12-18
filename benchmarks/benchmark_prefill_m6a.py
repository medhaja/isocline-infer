"""Microbenchmark and actual model packed-prefill A/B, with quality gates."""
import argparse
import gc
import json
import os
import statistics
import time
from pathlib import Path

import torch

from isocline_infer.models.prefill_attention import prefill_attention, prefill_stats, reset_prefill_stats


def emit(**row):
    print(json.dumps(row,allow_nan=False),flush=True)


def quality(base,other):
    a,b=base.float(),other.float()
    finite=bool(torch.isfinite(b).all().item())
    if not finite:return dict(finite=False,relative_rmse=None,max_abs=None)
    return dict(finite=True,relative_rmse=float((b-a).norm()/a.norm().clamp_min(1e-8)),
                max_abs=float((b-a).abs().max()))


def measure(fn, repeats):
    reset_prefill_stats()
    fn() # initialize kernels and shape choices outside measurement
    torch.cuda.synchronize()
    warmup_stats=prefill_stats()
    reset_prefill_stats()
    durations=[];peaks=[];result=None
    for _ in range(repeats):
        result=None
        torch.cuda.synchronize()
        current=torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        t=time.perf_counter()
        result=fn()
        torch.cuda.synchronize()
        durations.append((time.perf_counter()-t)*1000)
        peaks.append((torch.cuda.max_memory_allocated()-current)/2**20)
    return result,dict(ms=statistics.median(durations),peak_extra_mib=max(peaks),
                       samples_ms=durations,paths=prefill_stats()["paths"],
                       unsupported_warmup=warmup_stats["unsupported"])


@torch.inference_mode()
def micro(repeats):
    rows=[]
    for q_len,k_len in [(128,128),(512,512),(1024,1024),(2048,2048),
                         (4096,4096),(128,641),(128,2048),(256,4093)]:
        torch.manual_seed(173)
        q=torch.randn(1,q_len,14,64,device="cuda",dtype=torch.float16).transpose(1,2)
        k=torch.randn(1,k_len,2,64,device="cuda",dtype=torch.float16).transpose(1,2)
        v=torch.randn_like(k)
        reset_prefill_stats(clear_choices=True)
        ref,base=measure(lambda:prefill_attention(q,k,v,mode="reference"),repeats)
        for arm in ("auto","tiled"):
            actual,metrics=measure(lambda:prefill_attention(q,k,v,mode=arm),repeats)
            qual=quality(ref,actual)
            passed=qual["finite"] and qual["relative_rmse"]<=.01
            row=dict(stage="micro",q=q_len,k=k_len,arm=arm,reference=base,candidate=metrics,
                     quality=qual,quality_pass=passed,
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
    model=load_model(a.model or cfg.model_path,weight_quantization="fp16").eval()
    tok=Tokenizer(a.model or cfg.model_path)
    text=("Paged attention manages the key and value cache in blocks. "
          "A continuous scheduler processes requests independently. "
          "Explain why causal masks must preserve the earlier context. ")*300
    ids=list(tok.encode_chat([{"role":"user","content":text}]))
    rows=[]
    for kv in a.kv:
        os.environ["ISOCLINE_INFER_KV_CACHE_DTYPE"]=kv
        ex=BatchedModelExecutor(model,num_blocks=272,block_size=16)
        # This is the packed executor (same attention route as HTTP serving),
        # no prefix reuse and no speculative decode; compare identical inputs.
        for length,chunk in [(512,512),(1024,1024),(2048,2048),(2048,128),(4096,128)]:
            prompt=ids[:length]
            assert len(prompt)==length
            def run(mode):
                os.environ["ISOCLINE_INFER_PREFILL_ATTENTION"]=mode
                state=ex.create_request("p")
                checkpoints=[]
                try:
                    for start in range(0,length,chunk):
                        logits=ex.execute_batch([BatchItem(state,prompt[start:start+chunk])])
                        checkpoints.append(logits.float().clone())
                    assert state.length==length
                    return torch.cat(checkpoints,dim=0)
                finally:
                    ex.release_request(state);ex.clear_prefix_cache()
                    ex.cache.allocator.check_invariants()
                    assert ex.cache.allocator.num_free==272
            reset_prefill_stats(clear_choices=True)
            ref,base=measure(lambda:run("reference"),a.repeats)
            actual,metrics=measure(lambda:run("auto"),a.repeats)
            qual=quality(ref,actual)
            greedy=bool(torch.equal(ref.argmax(-1),actual.argmax(-1)))
            final_greedy=bool(ref[-1].argmax()==actual[-1].argmax())
            top5_base=ref.topk(5,-1).indices
            top5_actual=actual.topk(5,-1).indices
            overlap=float((top5_base.unsqueeze(-1)==top5_actual.unsqueeze(-2)).any(-1).float().mean())
            passed=qual["finite"] and qual["relative_rmse"]<=.02 and greedy and overlap>=.95
            row=dict(stage="model",kv=kv,length=length,chunk=chunk,
                     pool_mib=ex.cache.memory_mib,reference=base,candidate=metrics,
                     reference_prompt_tps=length*1000/base["ms"],candidate_prompt_tps=length*1000/metrics["ms"],
                     quality=qual,all_checkpoint_top1_equal=greedy,final_top1_equal=final_greedy,
                     mean_top5_overlap=overlap,quality_pass=passed,
                     speedup=base["ms"]/metrics["ms"] if passed else None,
                     peak_reduction_mib=base["peak_extra_mib"]-metrics["peak_extra_mib"])
            emit(**row);rows.append(row)
            del ref,actual
        del ex;gc.collect();torch.cuda.empty_cache()
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repeats",type=int,default=3)
    p.add_argument("--kv",nargs="+",default=["fp16","k8g8_v4a16"],choices=["fp16","int8_g32","k8g8_v4a16"])
    p.add_argument("--model",default=None)
    p.add_argument("--micro-only",action="store_true")
    p.add_argument("--output",default="v2_m6a_summary.json")
    a=p.parse_args()
    if not 1<=a.repeats<=10:p.error("repeats must be 1..10")
    os.environ.update(ISOCLINE_INFER_BATCHED_GRAPH="0",ISOCLINE_INFER_VECTORIZED_DECODE="1",
                      ISOCLINE_INFER_INT8_KV_DECODE="native",ISOCLINE_INFER_MIXED_KV_DECODE="native")
    if not torch.cuda.is_available():raise RuntimeError("CUDA required")
    emit(stage="device",gpu=torch.cuda.get_device_name(),torch=str(torch.__version__))
    micro_rows=micro(a.repeats)
    model_rows=[] if a.micro_only else model_bench(a)
    report=dict(schema=1,gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
                config=vars(a),micro=micro_rows,model=model_rows,
                all_quality_pass=all(r["quality_pass"] for r in micro_rows+model_rows))
    Path(a.output).write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    emit(stage="final",all_quality_pass=report["all_quality_pass"],
         micro_cases=len(micro_rows),model_cases=len(model_rows))
    print("M6A PREFILL BENCHMARK COMPLETE",flush=True)


if __name__=="__main__":main()
