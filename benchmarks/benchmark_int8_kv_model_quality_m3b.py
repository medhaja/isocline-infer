"""Small paired real-Qwen teacher-forced quality smoke test (same weight tensors)."""
import argparse
import json
import os
import torch
import torch.nn.functional as F

PROMPTS=(
    "Explain why the sky appears blue in one short paragraph.",
    "Write a simple Python function to calculate a factorial.",
    "What is the difference between memory and storage in a computer?",
)

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps",type=int,default=8)
    a=p.parse_args()
    if not 2<=a.steps<=32:p.error("steps must be 2..32")
    # Explicitly set the paired graph regime before importing model modules.
    os.environ.update(ISOCLINE_INFER_BATCHED_GRAPH="1",ISOCLINE_INFER_PADDED_GRAPH="1",
                      ISOCLINE_INFER_REUSE_GRAPH_METADATA="1",ISOCLINE_INFER_MAX_DECODE_GRAPHS="6",
                      ISOCLINE_INFER_MAX_CONTEXT_PADDING_RATIO="3",ISOCLINE_INFER_GRAPH_GREEDY="0",
                      ISOCLINE_INFER_VECTORIZED_DECODE="1",ISOCLINE_INFER_NATIVE_PAGED_ATTENTION="0")
    from isocline_infer.server.config import ServerConfig
    from isocline_infer.models.weight_loader import load_model
    from isocline_infer.models.tokenizer import Tokenizer
    from isocline_infer.engine.batch_executor import BatchedModelExecutor
    from isocline_infer.engine.batch import BatchItem
    from isocline_infer.memory.int8_paged_cache import Int8PagedKVCache
    cfg=ServerConfig()
    model=load_model(cfg.model_path,weight_quantization="fp16").eval()
    tokenizer=Tokenizer(cfg.model_path)
    ids=[tokenizer.encode_chat([{"role":"user","content":s}]) for s in PROMPTS]
    os.environ["ISOCLINE_INFER_KV_CACHE_DTYPE"]="fp16"
    fp=BatchedModelExecutor(model,num_blocks=64,block_size=16)
    os.environ["ISOCLINE_INFER_KV_CACHE_DTYPE"]="int8"
    quant=BatchedModelExecutor(model,num_blocks=64,block_size=16)
    assert isinstance(quant.cache,Int8PagedKVCache)
    states=[[ex.create_request(f"q{i}") for i in range(len(ids))] for ex in (fp,quant)]
    rows=[]
    for step in range(a.steps+1):
        vals=[]
        for ex,ss in zip((fp,quant),states):
            vals.append(ex.execute_batch([BatchItem(s,t) for s,t in zip(ss,ids)]).float())
        f,q=vals
        if not (torch.isfinite(f).all() and torch.isfinite(q).all()):raise RuntimeError("Nonfinite logits")
        delta=(f-q).square().mean(-1).sqrt()/f.square().mean(-1).sqrt().clamp_min(1e-8)
        top=f.argmax(-1);qtop=q.argmax(-1)
        kl=F.kl_div(F.log_softmax(q,-1),F.log_softmax(f,-1),log_target=True,reduction="none").sum(-1)
        for i in range(len(ids)):
            r=dict(stage="step",step=step,prompt=i,relative_logit_rmse=delta[i].item(),
                   kl_fp16_to_int8=max(0.,kl[i].item()),top1_match=bool(top[i]==qtop[i]),
                   fp16_top1_in_int8_top5=bool((q[i].topk(5).indices==top[i]).any()))
            rows.append(r);print(json.dumps(r,allow_nan=False),flush=True)
        # Teacher forcing: same history in both caches even if top tokens differ.
        ids=[[int(t)] for t in top.tolist()]
    for ex,ss in zip((fp,quant),states):
        assert ex.decode_graphs.captures>0 and ex.decode_graphs.replays>0
        for s in ss:ex.release_request(s)
        ex.clear_prefix_cache()
        assert ex.cache.allocator.num_free==64
    worst=max(r["relative_logit_rmse"] for r in rows)
    summary=dict(stage="summary",samples=len(rows),max_relative_logit_rmse=worst,
                 mean_relative_logit_rmse=sum(r["relative_logit_rmse"] for r in rows)/len(rows),
                 top1_agreement=sum(r["top1_match"] for r in rows)/len(rows),
                 top5_inclusion=sum(r["fp16_top1_in_int8_top5"] for r in rows)/len(rows),
                 fp16_graph_replays=fp.decode_graphs.replays,int8_graph_replays=quant.decode_graphs.replays,
                 note="Finite logits and smoke threshold only; not comprehensive language-model evaluation")
    print(json.dumps(summary,allow_nan=False),flush=True)
    if worst>.12:raise RuntimeError("Real model smoke gate exceeded 12% logit relative RMSE")
    print("ALL M3B REAL MODEL QUALITY SMOKE CHECKS PASSED",flush=True)
if __name__=="__main__":main()
