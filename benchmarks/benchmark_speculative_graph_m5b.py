"""Graph-based speculative verification vs same-target single-token graph baseline."""
import argparse
import gc
import json
import os
import statistics
import time
from pathlib import Path
import torch
from benchmarks.benchmark_speculative_m5a import COPY,NATURAL,emit


def first_difference(base,other):
    for rid,b in base.items():
        a=other[rid]
        if b!=a:
            x,y=b["token_ids"],a["token_ids"]
            i=next((j for j,(u,v) in enumerate(zip(x,y)) if u!=v),min(len(x),len(y)))
            return dict(request=rid,position=i,baseline=x[i:i+5],candidate=y[i:i+5],
                        baseline_finish=b["finish_reason"],candidate_finish=a["finish_reason"])
    return None


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kv",nargs="+",choices=("fp16","int8_g32","k8g8_v4a16"),
                   default=["fp16","k8g8_v4a16"])
    p.add_argument("--batch-sizes",nargs="+",type=int,choices=(1,2,4),default=[1,4])
    p.add_argument("--max-tokens",type=int,default=32)
    p.add_argument("--repeats",type=int,default=2)
    p.add_argument("--output",default="v2_m5b_summary.json")
    a=p.parse_args()
    if not 2<=a.max_tokens<=128 or not 1<=a.repeats<=5:p.error("Invalid benchmark settings")
    if len(set(a.kv))!=len(a.kv) or len(set(a.batch_sizes))!=len(a.batch_sizes):p.error("Duplicate settings")
    os.environ.update(ISOCLINE_INFER_BATCHED_GRAPH="1",ISOCLINE_INFER_PADDED_GRAPH="1",
                      ISOCLINE_INFER_REUSE_GRAPH_METADATA="1",ISOCLINE_INFER_MAX_DECODE_GRAPHS="16",
                      ISOCLINE_INFER_MAX_CONTEXT_PADDING_RATIO="3",ISOCLINE_INFER_GRAPH_GREEDY="1",
                      ISOCLINE_INFER_VECTORIZED_DECODE="1",ISOCLINE_INFER_NATIVE_PAGED_ATTENTION="0",
                      ISOCLINE_INFER_INT8_KV_DECODE="native",ISOCLINE_INFER_MIXED_KV_DECODE="native")
    from isocline_infer.server.config import ServerConfig
    from isocline_infer.models.weight_loader import load_model
    from isocline_infer.models.tokenizer import Tokenizer
    from isocline_infer.engine.speculative import GreedyRequest,SpeculativeGenerator
    from isocline_infer.engine.speculative_graph import GraphSpeculativeExecutor
    cfg=ServerConfig()
    model=load_model(cfg.model_path,weight_quantization="fp16").eval()
    tok=Tokenizer(cfg.model_path)
    arms={"baseline":(0,2),"graph4":(4,2),"conservative2":(2,3)}
    results=[];summaries=[]
    for mode in a.kv:
        os.environ["ISOCLINE_INFER_KV_CACHE_DTYPE"]=mode
        # Each KV format shares a registry between all arms and workloads.
        ex=GraphSpeculativeExecutor(model,num_blocks=128,block_size=16)
        emit(stage="cache",mode=mode,pool_mib=ex.cache.memory_mib,
             gpu=torch.cuda.get_device_name(),torch=str(torch.__version__))
        for workload,prompts in (("copy",COPY),("natural",NATURAL)):
            for batch in a.batch_sizes:
                req=[GreedyRequest(f"r{i}",tuple(tok.encode_chat([{"role":"user","content":s}])),a.max_tokens)
                     for i,s in enumerate(prompts[:batch])]
                def run(arm,timed):
                    k,n=arms[arm]
                    gen=SpeculativeGenerator(ex,max_draft=k,min_ngram=n,stop_ids=tok.stop_token_ids)
                    captures0=ex.decode_graphs.captures;replays0=ex.decode_graphs.replays
                    s0=ex.speculative_stats()
                    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
                    t0=time.perf_counter()
                    result,stats=gen.generate_many(req)
                    torch.cuda.synchronize()
                    elapsed=time.perf_counter()-t0
                    assert not ex.cache.requests and ex.cache.allocator.num_free==128
                    ex.cache.allocator.check_invariants()
                    n=sum(len(r["token_ids"]) for r in result.values())
                    assert n==stats["emitted_tokens"]
                    s1=ex.speculative_stats()
                    rounds={k:s1[k]-s0[k] for k in s0}
                    row=dict(arm=arm,mode=mode,workload=workload,batch=batch,
                        draft=k,elapsed_s=elapsed,tps=n/elapsed,generated_tokens=n,
                        graph_captures=ex.decode_graphs.captures-captures0,
                        graph_replays=ex.decode_graphs.replays-replays0,
                        peak_memory_mib=torch.cuda.max_memory_allocated()/2**20,
                        stats=stats,verification=rounds,result=result)
                    if not timed:emit(stage="warmup",mode=mode,workload=workload,batch=batch,
                        arm=arm,graph_captures=row["graph_captures"])
                    return row
                # Warm every actual output trajectory before timing.
                for arm in arms:run(arm,False)
                pairs=[]
                for trial in range(1,a.repeats+1):
                    order=list(arms) if trial%2 else list(reversed(arms))
                    rows={arm:run(arm,True) for arm in order}
                    b=rows["baseline"]
                    for arm in list(arms)[1:]:
                        s=rows[arm]
                        diff=first_difference(b["result"],s["result"])
                        parity=diff is None
                        warmed=b["graph_captures"]==0 and s["graph_captures"]==0
                        pair=dict(stage="pair",mode=mode,workload=workload,batch=batch,trial=trial,
                            arm=arm,exact_token_parity=parity,no_timed_capture=warmed,
                            first_difference=diff,baseline=b,speculative=s,
                            speedup=s["tps"]/b["tps"] if parity and warmed else None)
                        emit(**pair);results.append(pair);pairs.append(pair)
                for arm in list(arms)[1:]:
                    ps=[r for r in pairs if r["arm"]==arm]
                    parity=all(r["exact_token_parity"] for r in ps)
                    warmed=all(r["no_timed_capture"] for r in ps)
                    b=statistics.median(r["baseline"]["tps"] for r in ps)
                    s=statistics.median(r["speculative"]["tps"] for r in ps)
                    proposed=sum(r["speculative"]["stats"]["proposed_tokens"] for r in ps)
                    accepted=sum(r["speculative"]["stats"]["accepted_draft_tokens"] for r in ps)
                    rounds=sum(r["speculative"]["verification"]["speculative_rounds"] for r in ps)
                    hits=sum(r["speculative"]["verification"]["speculative_graph_replays"] for r in ps)
                    summary=dict(mode=mode,workload=workload,batch=batch,arm=arm,
                        baseline_tps=b,speculative_tps=s,exact_token_parity=parity,
                        no_timed_capture=warmed,speedup=s/b if parity and warmed else None,
                        median_baseline_decode_calls=statistics.median(r["baseline"]["stats"]["target_decode_calls"] for r in ps),
                        median_speculative_decode_calls=statistics.median(r["speculative"]["stats"]["target_decode_calls"] for r in ps),
                        proposed=proposed,accepted=accepted,
                        acceptance_rate=accepted/proposed if proposed else None,
                        speculative_rounds=rounds,speculative_graph_replays=hits,
                        speculative_graph_coverage=hits/rounds if rounds else None,
                        rolled_back=sum(r["speculative"]["stats"]["rolled_back_tokens"] for r in ps),
                        all_trials_faster=parity and warmed and all(r["speedup"]>1. for r in ps))
                    emit(stage="summary_case",**summary);summaries.append(summary)
        emit(stage="graph_registry",mode=mode,stats=ex.decode_graphs.stats())
        ex.clear_prefix_cache();del ex;gc.collect();torch.cuda.empty_cache()
    report=dict(schema=1,gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
                weight_mode="fp16",settings=vars(a),summaries=summaries,raw_pairs=results,
                all_exact_token_parity=all(s["exact_token_parity"] for s in summaries),
                note="Offline paired benchmark, no HTTP claims. Only parity-preserving, warmed comparisons have speedups.")
    Path(a.output).write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    emit(stage="final",all_exact_token_parity=report["all_exact_token_parity"],
         summaries=summaries)
    print("M5B GRAPH SPECULATIVE BENCHMARK COMPLETE",flush=True)

if __name__=="__main__":main()
