"""Paired Qwen teacher-forced evaluation with original and independent prompts."""
import argparse
import gc
import json
import os
from pathlib import Path
import torch
import torch.nn.functional as F

from isocline_infer.memory.mixed_kv_native_cache import NativeMixedKVCache, MODE
from isocline_infer.memory.mixed_kv_reference import MixedKVReferenceCache
from benchmarks.benchmark_mixed_kv_quality_m4b import ORIGINAL,HOLDOUT,CONTROL,emit,summarize

ARMS=("mixed_native","mixed_dense","mixed_reference")

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps",type=int,default=8)
    p.add_argument("--output",default="v2_m4c_quality_summary.json")
    a=p.parse_args()
    if not 2<=a.steps<=32:p.error("steps must be 2..32")
    os.environ.update(ISOCLINE_INFER_BATCHED_GRAPH="1",ISOCLINE_INFER_PADDED_GRAPH="1",
                      ISOCLINE_INFER_REUSE_GRAPH_METADATA="1",ISOCLINE_INFER_MAX_DECODE_GRAPHS="6",
                      ISOCLINE_INFER_MAX_CONTEXT_PADDING_RATIO="3",ISOCLINE_INFER_GRAPH_GREEDY="0",
                      ISOCLINE_INFER_VECTORIZED_DECODE="1",ISOCLINE_INFER_NATIVE_PAGED_ATTENTION="0",
                      ISOCLINE_INFER_INT8_KV_DECODE="native")
    from isocline_infer.server.config import ServerConfig
    from isocline_infer.models.weight_loader import load_model
    from isocline_infer.models.tokenizer import Tokenizer
    from isocline_infer.engine.batch_executor import BatchedModelExecutor
    from isocline_infer.engine.batch import BatchItem
    from isocline_infer.memory.int8_group_paged_cache import GroupInt8PagedKVCache
    cfg=ServerConfig()
    model=load_model(cfg.model_path,weight_quantization="fp16").eval()
    tokenizer=Tokenizer(cfg.model_path)
    def run(arm,initial,history=None):
        mode=MODE if arm in ARMS else arm
        backend=arm.split("_",1)[1] if arm in ARMS else "reference"
        os.environ["ISOCLINE_INFER_KV_CACHE_DTYPE"]=mode
        os.environ["ISOCLINE_INFER_MIXED_KV_DECODE"]=backend
        ex=BatchedModelExecutor(model,num_blocks=64,block_size=16)
        if arm in ("mixed_native","mixed_dense"):
            assert isinstance(ex.cache,NativeMixedKVCache)
            assert ex.cache.decode_backend==backend
        elif arm=="mixed_reference":
            assert type(ex.cache) is MixedKVReferenceCache
        elif arm==CONTROL:
            assert isinstance(ex.cache,GroupInt8PagedKVCache)
            assert ex.cache.decode_backend=="native"
        pool_bytes=ex.cache.memory_bytes
        ss=[ex.create_request(f"q{i}") for i in range(len(initial))]
        data=[];trajectory=[];ids=initial
        for step in range(a.steps+1):
            if history is not None:ids=history[step]
            trajectory.append(ids)
            logits=ex.execute_batch([BatchItem(s,t) for s,t in zip(ss,ids)]).float()
            if not torch.isfinite(logits).all():raise RuntimeError(f"Nonfinite logits: {mode}")
            data.append(logits.cpu())
            ids=[[int(t)] for t in logits.argmax(-1).tolist()]
        replays=ex.decode_graphs.replays
        assert ex.decode_graphs.captures>0 and replays>0
        for s in ss:ex.release_request(s)
        ex.clear_prefix_cache();assert ex.cache.allocator.num_free==64
        del ex;gc.collect();torch.cuda.empty_cache()
        return data,trajectory,replays,pool_bytes

    def suite(name,prompts,arms):
        initial=[tokenizer.encode_chat([{"role":"user","content":s}]) for s in prompts]
        base,history,replays,pool=run("fp16",initial)
        emit(stage="baseline",suite=name,graph_replays=replays,pool_bytes=pool,
             prompt_tokens=[len(s) for s in initial])
        results=[]
        for arm in arms:
            out,_,replays,pool=run(arm,initial,history)
            results.append(summarize(arm,name,base,out,replays,pool))
        return results

    original=suite("original",ORIGINAL,[CONTROL,*ARMS])
    holdout=suite("holdout",HOLDOUT,[CONTROL,*ARMS])
    eligible=[s["arm"] for s in original if s["arm"] in ARMS[:2] and s["passes"]]
    selected=[s["arm"] for s in holdout if s["arm"] in eligible and s["passes"]]
    result=dict(schema=1,gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
                steps=a.steps,max_raw_rmse_gate=.12,top1_gate=.90,top5_gate=.95,
                original=original,holdout=holdout,original_passers=eligible,selected=selected,
                mode=MODE,note="Two small smoke suites; no broad quality claim. FP16 weights in every arm.")
    Path(a.output).write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf-8")
    emit(stage="summary",**result)
    print("M4C NATIVE ROUTE PASSED BOTH SUITES" if selected else
          "NO M4C NATIVE ROUTE PASSED BOTH SUITES; RETAIN VALIDATED INT8 G32",flush=True)

if __name__=="__main__":main()
