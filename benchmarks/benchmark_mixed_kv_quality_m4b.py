"""Paired Qwen teacher-forced evaluation with original and independent prompts."""
import argparse
import gc
import json
import os
from pathlib import Path
import torch
import torch.nn.functional as F

from isocline_infer.memory.mixed_kv_reference import FORMATS, MixedKVReferenceCache
from isocline_infer.memory.packed_kv_reference import PackedKVReferenceCache

ORIGINAL = (
    "Explain why the sky appears blue in one short paragraph.",
    "Write a simple Python function to calculate a factorial.",
    "What is the difference between memory and storage in a computer?",
)
HOLDOUT = (
    "Explain how a refrigerator transfers heat, using a simple analogy.",
    "Write a SQL query that returns each department and its average salary.",
    "Read these facts: A bus has 40 seats. 19 passengers board at the first stop. "
    "At the second stop, 7 passengers leave and 11 board. At the third stop, "
    "5 passengers leave and 9 board. The driver is not counted as a passenger. "
    "How many passenger seats are empty after the third stop? Show your reasoning.",
)
CONTROL = "int8_g32"
PREVIOUS = "k8v4_g16"


def emit(**fields):
    print(json.dumps(fields, allow_nan=False), flush=True)


def summarize(arm, suite, baseline, output, replays, pool_bytes):
    rows = []
    for step, (f, q) in enumerate(zip(baseline, output)):
        raw = (f-q).square().mean(-1).sqrt()/f.square().mean(-1).sqrt().clamp_min(1e-8)
        fc, qc = f-f.mean(-1,keepdim=True), q-q.mean(-1,keepdim=True)
        centered = (fc-qc).square().mean(-1).sqrt()/fc.square().mean(-1).sqrt().clamp_min(1e-8)
        kl = F.kl_div(F.log_softmax(q,-1),F.log_softmax(f,-1),log_target=True,reduction="none").sum(-1)
        top = f.argmax(-1)
        for i in range(f.shape[0]):
            r = dict(arm=arm,suite=suite,step=step,prompt=i,relative_logit_rmse=raw[i].item(),
                     centered_relative_rmse=centered[i].item(),kl_fp16_to_candidate=max(0.,kl[i].item()),
                     top1_match=bool(top[i]==q[i].argmax()),
                     top5_inclusion=bool((q[i].topk(5).indices==top[i]).any()))
            rows.append(r)
            emit(stage="step",**r)
    worst=max(r["relative_logit_rmse"] for r in rows)
    s=dict(arm=arm,suite=suite,samples=len(rows),max_relative_logit_rmse=worst,
           mean_relative_logit_rmse=sum(r["relative_logit_rmse"] for r in rows)/len(rows),
           max_centered_relative_rmse=max(r["centered_relative_rmse"] for r in rows),
           max_kl=max(r["kl_fp16_to_candidate"] for r in rows),
           top1_agreement=sum(r["top1_match"] for r in rows)/len(rows),
           top5_inclusion=sum(r["top5_inclusion"] for r in rows)/len(rows),
           graph_replays=replays,pool_bytes=pool_bytes)
    s["passes"]=worst<=.12 and s["top1_agreement"]>=.90 and s["top5_inclusion"]>=.95
    emit(stage="arm_summary",**s)
    return s


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps",type=int,default=8)
    p.add_argument("--output",default="v2_m4b_quality_summary.json")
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
    def run(mode,initial,history=None):
        os.environ["ISOCLINE_INFER_KV_CACHE_DTYPE"]=mode
        ex=BatchedModelExecutor(model,num_blocks=64,block_size=16)
        if mode in FORMATS:
            assert isinstance(ex.cache,MixedKVReferenceCache)
        elif mode==CONTROL:
            assert isinstance(ex.cache,GroupInt8PagedKVCache)
            assert ex.cache.decode_backend=="native"
        elif mode==PREVIOUS:
            assert type(ex.cache) is PackedKVReferenceCache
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

    original=suite("original",ORIGINAL,[CONTROL,PREVIOUS,*FORMATS])
    eligible=[s["arm"] for s in original if s["arm"] in FORMATS and s["passes"]]
    # Independent prompts are not used to tune formats; run them once for
    # the original-suite passers and the current validated INT8 comparator.
    holdout=suite("holdout",HOLDOUT,[CONTROL,*eligible])
    passed=[s for s in holdout if s["arm"] in eligible and s["passes"]]
    smallest=min((s["pool_bytes"] for s in passed),default=None)
    selected=[s["arm"] for s in passed if s["pool_bytes"]==smallest]
    result=dict(schema=1,gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
                steps=a.steps,max_raw_rmse_gate=.12,top1_gate=.90,top5_gate=.95,
                original=original,holdout=holdout,original_passers=eligible,selected=selected,
                note="Two small smoke suites; no broad quality claim. FP16 weights in every arm.")
    Path(a.output).write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf-8")
    emit(stage="summary",**result)
    print("M4B CANDIDATE PASSED BOTH SUITES" if selected else
          "NO M4B CANDIDATE PASSED BOTH SUITES; RETAIN VALIDATED INT8 G32",flush=True)

if __name__=="__main__":main()
