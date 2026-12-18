"""Real-Qwen paired offline greedy generation: n-gram draft vs ordinary decode.

Each timed arm includes prefill and all output generation; graph capture warmed
outside timing. Token parity is required for a speedup claim. No HTTP traffic
or scheduler integration in this milestone.
"""
import argparse
import gc
import json
import os
import statistics
import time
from pathlib import Path
import torch

COPY=(
    "Repeat exactly the text after the colon, with no explanation: "
    "alpha beta gamma delta alpha beta gamma delta alpha beta gamma delta alpha beta gamma delta.",
    "Copy this sequence exactly, without quotes: "
    "red green blue yellow red green blue yellow red green blue yellow red green blue yellow.",
    "Repeat this exact list: 11 22 33 44 55 11 22 33 44 55 11 22 33 44 55.",
    "Return the following text verbatim: "
    "one two three four five one two three four five one two three four five.",
)
NATURAL=(
    "Explain why the sky appears blue in one short paragraph.",
    "Write a simple Python function that calculates a factorial.",
    "What is the difference between memory and storage in a computer?",
    "Describe three ways to make a small garden more water efficient.",
)

def emit(**r):print(json.dumps(r,allow_nan=False),flush=True)

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kv",nargs="+",choices=("fp16","int8_g32","k8g8_v4a16"),
                   default=["fp16","k8g8_v4a16"])
    p.add_argument("--batch-sizes",nargs="+",type=int,choices=(1,2,4),default=[1,4])
    p.add_argument("--max-tokens",type=int,default=32)
    p.add_argument("--draft",type=int,default=4)
    p.add_argument("--repeats",type=int,default=2)
    p.add_argument("--output",default="v2_m5a_summary.json")
    a=p.parse_args()
    if not 2<=a.max_tokens<=128 or not 1<=a.draft<=8 or not 1<=a.repeats<=5:
        p.error("Invalid benchmark settings")
    if len(set(a.kv))!=len(a.kv) or len(set(a.batch_sizes))!=len(a.batch_sizes):
        p.error("Duplicate settings")
    os.environ.update(ISOCLINE_INFER_BATCHED_GRAPH="1",ISOCLINE_INFER_PADDED_GRAPH="1",
                      ISOCLINE_INFER_REUSE_GRAPH_METADATA="1",ISOCLINE_INFER_MAX_DECODE_GRAPHS="12",
                      ISOCLINE_INFER_MAX_CONTEXT_PADDING_RATIO="3",ISOCLINE_INFER_GRAPH_GREEDY="1",
                      ISOCLINE_INFER_VECTORIZED_DECODE="1",ISOCLINE_INFER_NATIVE_PAGED_ATTENTION="0",
                      ISOCLINE_INFER_INT8_KV_DECODE="native",ISOCLINE_INFER_MIXED_KV_DECODE="native")
    from isocline_infer.server.config import ServerConfig
    from isocline_infer.models.weight_loader import load_model
    from isocline_infer.models.tokenizer import Tokenizer
    from isocline_infer.engine.speculative_executor import SpeculativeExecutor
    from isocline_infer.engine.speculative import GreedyRequest,SpeculativeGenerator
    cfg=ServerConfig()
    model=load_model(cfg.model_path,weight_quantization="fp16").eval()
    tok=Tokenizer(cfg.model_path)
    results=[];summaries=[]
    for mode in a.kv:
        os.environ["ISOCLINE_INFER_KV_CACHE_DTYPE"]=mode
        ex=SpeculativeExecutor(model,num_blocks=128,block_size=16)
        emit(stage="cache",mode=mode,pool_mib=ex.cache.memory_mib,
             gpu=torch.cuda.get_device_name(),torch=str(torch.__version__))
        for workload,prompts in (("copy",COPY),("natural",NATURAL)):
            for batch in a.batch_sizes:
                req=[GreedyRequest(f"r{i}",tuple(tok.encode_chat([{"role":"user","content":s}])),a.max_tokens)
                     for i,s in enumerate(prompts[:batch])]
                def run(k,timed):
                    gen=SpeculativeGenerator(ex,max_draft=k,stop_ids=tok.stop_token_ids)
                    captures0=ex.decode_graphs.captures
                    replays0=ex.decode_graphs.replays
                    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
                    t0=time.perf_counter()
                    result,stats=gen.generate_many(req)
                    torch.cuda.synchronize()
                    elapsed=time.perf_counter()-t0
                    assert not ex.cache.requests and ex.cache.allocator.num_free==128
                    ex.cache.allocator.check_invariants()
                    n=sum(len(r["token_ids"]) for r in result.values())
                    assert n==stats["emitted_tokens"]
                    row=dict(mode=mode,workload=workload,batch=batch,draft=k,
                        elapsed_s=elapsed,tps=n/elapsed,generated_tokens=n,
                        graph_captures=ex.decode_graphs.captures-captures0,
                        graph_replays=ex.decode_graphs.replays-replays0,
                        peak_memory_mib=torch.cuda.max_memory_allocated()/2**20,
                        stats=stats,result=result)
                    if not timed:emit(stage="warmup",mode=mode,workload=workload,batch=batch,draft=k,
                                      graph_captures=row["graph_captures"])
                    return row
                # Each route warms its actual shape sequence, including graphs.
                run(0,False);run(a.draft,False)
                pairs=[]
                for trial in range(1,a.repeats+1):
                    arms=(0,a.draft) if trial%2 else (a.draft,0)
                    rows={k:run(k,True) for k in arms}
                    base,spec=rows[0],rows[a.draft]
                    parity=base["result"]==spec["result"]
                    pair=dict(stage="pair",mode=mode,workload=workload,batch=batch,trial=trial,
                              exact_token_parity=parity,baseline=base,speculative=spec,
                              speedup=spec["tps"]/base["tps"] if parity else None)
                    emit(**pair);results.append(pair);pairs.append(pair)
                parity=all(r["exact_token_parity"] for r in pairs)
                b=statistics.median(r["baseline"]["tps"] for r in pairs)
                s=statistics.median(r["speculative"]["tps"] for r in pairs)
                summary=dict(mode=mode,workload=workload,batch=batch,baseline_tps=b,
                             speculative_tps=s,exact_token_parity=parity,
                             speedup=s/b if parity else None,
                             median_baseline_decode_calls=statistics.median(
                                 r["baseline"]["stats"]["target_decode_calls"] for r in pairs),
                             median_speculative_decode_calls=statistics.median(
                                 r["speculative"]["stats"]["target_decode_calls"] for r in pairs),
                             proposed=sum(r["speculative"]["stats"]["proposed_tokens"] for r in pairs),
                             accepted=sum(r["speculative"]["stats"]["accepted_draft_tokens"] for r in pairs),
                             rolled_back=sum(r["speculative"]["stats"]["rolled_back_tokens"] for r in pairs))
                emit(stage="summary_case",**summary);summaries.append(summary)
        ex.clear_prefix_cache()
        del ex;gc.collect();torch.cuda.empty_cache()
    report=dict(schema=1,gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
                weight_mode="fp16",settings=vars(a),summaries=summaries,raw_pairs=results,
                all_exact_token_parity=all(s["exact_token_parity"] for s in summaries),
                note="Offline end-to-end, not HTTP serving. Multi-token verification may miss single-token CUDA Graphs.")
    Path(a.output).write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    emit(stage="final",all_exact_token_parity=report["all_exact_token_parity"],summaries=summaries)
    print("M5A SPECULATIVE BENCHMARK COMPLETE",flush=True)

if __name__=="__main__":main()
