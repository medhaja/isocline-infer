"""Compare grouped INT8 quality on identical teacher-forced Qwen trajectories."""
import argparse,gc,json,os
from pathlib import Path
import torch
import torch.nn.functional as F

PROMPTS=(
    "Explain why the sky appears blue in one short paragraph.",
    "Write a simple Python function to calculate a factorial.",
    "What is the difference between memory and storage in a computer?",
)
ARMS=[(g,b) for g in (32,16) for b in ("native","dense")]

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps",type=int,default=8)
    p.add_argument("--output",default="v2_m3c_quality_summary.json")
    a=p.parse_args()
    if not 2<=a.steps<=32:p.error("steps must be 2..32")
    os.environ.update(NANOSERVE_BATCHED_GRAPH="1",NANOSERVE_PADDED_GRAPH="1",
                      NANOSERVE_REUSE_GRAPH_METADATA="1",NANOSERVE_MAX_DECODE_GRAPHS="6",
                      NANOSERVE_MAX_CONTEXT_PADDING_RATIO="3",NANOSERVE_GRAPH_GREEDY="0",
                      NANOSERVE_VECTORIZED_DECODE="1",NANOSERVE_NATIVE_PAGED_ATTENTION="0")
    from nanoserve.server.config import ServerConfig
    from nanoserve.models.weight_loader import load_model
    from nanoserve.models.tokenizer import Tokenizer
    from nanoserve.engine.batch_executor import BatchedModelExecutor
    from nanoserve.engine.batch import BatchItem
    from nanoserve.memory.int8_group_paged_cache import GroupInt8PagedKVCache
    cfg=ServerConfig();model=load_model(cfg.model_path,weight_quantization="fp16").eval()
    tokenizer=Tokenizer(cfg.model_path)
    initial=[tokenizer.encode_chat([{"role":"user","content":s}]) for s in PROMPTS]
    def run(mode,backend,history=None):
        os.environ["NANOSERVE_KV_CACHE_DTYPE"]=mode
        os.environ["NANOSERVE_INT8_KV_DECODE"]=backend
        ex=BatchedModelExecutor(model,num_blocks=64,block_size=16)
        if mode!="fp16":assert isinstance(ex.cache,GroupInt8PagedKVCache)
        ss=[ex.create_request(f"q{i}") for i in range(len(initial))]
        data=[];trajectory=[];ids=initial
        for step in range(a.steps+1):
            if history is not None:ids=history[step]
            trajectory.append(ids)
            logits=ex.execute_batch([BatchItem(s,t) for s,t in zip(ss,ids)]).float()
            if not torch.isfinite(logits).all():raise RuntimeError("Nonfinite logits")
            data.append(logits.cpu())
            ids=[[int(t)] for t in logits.argmax(-1).tolist()]
        replays=ex.decode_graphs.replays
        assert ex.decode_graphs.captures>0 and replays>0
        for s in ss:ex.release_request(s)
        ex.clear_prefix_cache();assert ex.cache.allocator.num_free==64
        del ex;gc.collect();torch.cuda.empty_cache()
        return data,trajectory,replays
    baseline,history,fp_replays=run("fp16","native")
    summaries=[]
    for group,backend in ARMS:
        arm=f"int8_g{group}_{backend}"
        output,_,replays=run(f"int8_g{group}",backend,history)
        rows=[]
        for step,(f,q) in enumerate(zip(baseline,output)):
            raw=(f-q).square().mean(-1).sqrt()/f.square().mean(-1).sqrt().clamp_min(1e-8)
            fc=f-f.mean(-1,keepdim=True);qc=q-q.mean(-1,keepdim=True)
            centered=(fc-qc).square().mean(-1).sqrt()/fc.square().mean(-1).sqrt().clamp_min(1e-8)
            kl=F.kl_div(F.log_softmax(q,-1),F.log_softmax(f,-1),log_target=True,reduction="none").sum(-1)
            top=f.argmax(-1)
            for i in range(len(initial)):
                r=dict(stage="step",arm=arm,step=step,prompt=i,relative_logit_rmse=raw[i].item(),
                       centered_relative_rmse=centered[i].item(),kl_fp16_to_int8=max(0.,kl[i].item()),
                       top1_match=bool(top[i]==q[i].argmax()),fp16_top1_in_int8_top5=bool((q[i].topk(5).indices==top[i]).any()))
                rows.append(r);print(json.dumps(r,allow_nan=False),flush=True)
        worst=max(r["relative_logit_rmse"] for r in rows)
        s=dict(arm=arm,group_size=group,decode_backend=backend,samples=len(rows),
               max_relative_logit_rmse=worst,mean_relative_logit_rmse=sum(r["relative_logit_rmse"] for r in rows)/len(rows),
               max_centered_relative_rmse=max(r["centered_relative_rmse"] for r in rows),
               max_kl=max(r["kl_fp16_to_int8"] for r in rows),
               top1_agreement=sum(r["top1_match"] for r in rows)/len(rows),
               top5_inclusion=sum(r["fp16_top1_in_int8_top5"] for r in rows)/len(rows),
               graph_replays=replays)
        # Preserve original 12% max raw RMSE gate; report additional metrics
        # and require practical top-k agreement. Do not tune gate post hoc.
        s["passes"]=worst<=.12 and s["top1_agreement"]>=.90 and s["top5_inclusion"]>=.95
        summaries.append(s);print(json.dumps(dict(stage="arm_summary",**s),allow_nan=False),flush=True)
    passed=[s for s in summaries if s["passes"]]
    group=max((s["group_size"] for s in passed),default=None)
    selected=[s["arm"] for s in passed if s["group_size"]==group]
    result=dict(schema=1,gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),steps=a.steps,
                fp16_graph_replays=fp_replays,summaries=summaries,selected=selected,
                max_raw_rmse_gate=.12,note="Small teacher-forced smoke test, not broad language-model quality")
    Path(a.output).write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf-8")
    print(json.dumps(dict(stage="summary",**result),allow_nan=False),flush=True)
    if not selected:raise RuntimeError("No grouped candidate passed the quality gates; retain FP16 KV")
    print("AT LEAST ONE M3C GROUPED INT8 KV QUALITY CANDIDATE PASSED",flush=True)
if __name__=="__main__":main()
