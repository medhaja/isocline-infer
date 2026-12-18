"""Same INT4 weights, FP16 vs compressed KV, two teacher-forced smoke suites."""
import argparse
import gc
import json
import os
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profile",default="int4_dispatch_sm86_g64.json")
    p.add_argument("--steps",type=int,default=8)
    p.add_argument("--output",default="v2_m9_cache_quality.json")
    a=p.parse_args()
    if not 2<=a.steps<=32:p.error("Invalid step count")
    for k in tuple(os.environ):
        if k.startswith("ISOCLINE_INFER_"):del os.environ[k]
    os.environ.update(ISOCLINE_INFER_WEIGHT_QUANTIZATION="int4",ISOCLINE_INFER_INT4_BACKEND="adaptive",
        ISOCLINE_INFER_INT4_GROUP_SIZE="64",ISOCLINE_INFER_INT4_DISPATCH_PROFILE=str(Path(a.profile).resolve()),
        ISOCLINE_INFER_BATCHED_GRAPH="1",ISOCLINE_INFER_PADDED_GRAPH="1",ISOCLINE_INFER_GRAPH_GREEDY="0",
        ISOCLINE_INFER_REUSE_GRAPH_METADATA="1",ISOCLINE_INFER_MAX_DECODE_GRAPHS="6",
        ISOCLINE_INFER_MAX_CONTEXT_PADDING_RATIO="3",ISOCLINE_INFER_GRAPH_MAX_CONTEXT="512",
        ISOCLINE_INFER_LONG_GRAPH_MAX_BATCH="4",ISOCLINE_INFER_VECTORIZED_DECODE="1",
        ISOCLINE_INFER_NATIVE_PAGED_ATTENTION="0",ISOCLINE_INFER_NATIVE_PAGED_ATTENTION_D128="0",
        ISOCLINE_INFER_ATTENTION_PRECISION="legacy",ISOCLINE_INFER_PREFILL_ATTENTION="reference",
        ISOCLINE_INFER_NATIVE_RMSNORM="1",ISOCLINE_INFER_FUSED_RESIDUAL_RMSNORM="1",
        ISOCLINE_INFER_FUSED_SWIGLU="1",ISOCLINE_INFER_INT8_KV_DECODE="native")
    import torch
    from isocline_infer.server.config import ServerConfig
    from isocline_infer.models.weight_loader import load_model
    from isocline_infer.models.int4_native_model import NativeInt4Linear
    from isocline_infer.models.tokenizer import Tokenizer
    from isocline_infer.engine.batch_executor import BatchedModelExecutor
    from isocline_infer.engine.batch import BatchItem
    from isocline_infer.memory.int8_group_paged_cache import GroupInt8PagedKVCache
    from isocline_infer.memory.mixed_kv_native_cache import NativeMixedKVCache
    from isocline_infer.kernels.preload import preload_cuda_extensions
    from benchmarks.benchmark_mixed_kv_quality_m4b import ORIGINAL,HOLDOUT,summarize
    if not torch.cuda.is_available():raise RuntimeError("CUDA required")
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    cfg=ServerConfig()
    model=load_model(cfg.model_path,weight_quantization="int4").eval()
    if model.config.head_dim!=64 or model.config.num_hidden_layers!=24:raise RuntimeError("Expected 0.5B geometry")
    if sum(isinstance(m,NativeInt4Linear) for m in model.modules())!=168:
        raise RuntimeError("Native INT4 adaptive weights missing")
    preload_cuda_extensions()
    tok=Tokenizer(cfg.model_path)

    @torch.inference_mode()
    def run(mode,initial,history=None):
        os.environ["ISOCLINE_INFER_KV_CACHE_DTYPE"]=mode
        os.environ["ISOCLINE_INFER_MIXED_KV_DECODE"]="native" if mode=="k8g8_v4a16" else "reference"
        ex=BatchedModelExecutor(model,num_blocks=64,block_size=16)
        if mode=="int8_g32":
            assert isinstance(ex.cache,GroupInt8PagedKVCache) and ex.cache.decode_backend=="native"
        if mode=="k8g8_v4a16":
            assert isinstance(ex.cache,NativeMixedKVCache) and ex.cache.decode_backend=="native"
        pool=ex.cache.memory_bytes
        states=[ex.create_request(f"m9q{i}") for i in range(len(initial))]
        outputs=[];trajectory=[];ids=initial
        try:
            for step in range(a.steps+1):
                if history is not None:ids=history[step]
                trajectory.append(ids)
                logits=ex.execute_batch([BatchItem(s,t) for s,t in zip(states,ids)],greedy=False).float()
                if not torch.isfinite(logits).all():raise RuntimeError(f"Nonfinite logits in {mode}")
                outputs.append(logits.cpu())
                ids=[[int(t)] for t in logits.argmax(-1).tolist()]
            replay=ex.decode_graphs.replays
            assert ex.decode_graphs.captures>0 and replay>0
        finally:
            for s in states:ex.release_request(s)
            ex.clear_prefix_cache();ex.cache.allocator.check_invariants()
            assert ex.cache.allocator.num_free==64
        del ex;gc.collect();torch.cuda.empty_cache()
        return outputs,trajectory,replay,pool

    report=dict(schema=1,weights="int4_adaptive_g64",steps=a.steps,
                gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
                max_raw_rmse_gate=.12,top1_gate=.90,top5_gate=.95,complete=False)
    try:
        for suite,prompts in (("original",ORIGINAL),("holdout",HOLDOUT)):
            initial=[tok.encode_chat([{"role":"user","content":s}]) for s in prompts]
            base,history,_,_=run("fp16",initial)
            report[suite]=[]
            for mode in ("int8_g32","k8g8_v4a16"):
                actual,_,replays,pool=run(mode,initial,history)
                report[suite].append(summarize(mode,suite,base,actual,replays,pool))
        report["qualified"]={mode:all(any(r["arm"]==mode and r["passes"] for r in report[s])
                          for s in ("original","holdout")) for mode in ("int8_g32","k8g8_v4a16")}
        report["complete"]=True
    finally:
        Path(a.output).write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    print(json.dumps(dict(stage="combined_cache_quality",**report),allow_nan=False),flush=True)


if __name__=="__main__":main()
