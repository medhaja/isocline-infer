"""Small real-checkpoint logit/storage smoke test, not a task-quality or TPS benchmark."""
import argparse
import gc
import json
import os

import torch
import torch.nn.functional as F

PROMPTS=[
    "The capital of India is",
    "Python is a programming language",
    "The result of 2 + 2 is",
    "GPU memory management is important",
    "Once upon a time",
    "The largest planet in the solar system is",
    "To reverse a list in Python, you can use",
    "A database index improves query performance because"
]


@torch.inference_mode()
def run(path, mode, ids, group=None):
    from isocline_infer.models.weight_loader import load_model
    from isocline_infer.models.quantization import Int8Linear
    from isocline_infer.models.int4_quantization import Int4Linear
    os.environ["ISOCLINE_INFER_INT8_BACKEND"]="reference"
    if group is not None:
        os.environ["ISOCLINE_INFER_INT4_GROUP_SIZE"]=str(group)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    base=torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    model=load_model(path,device="cuda",dtype=torch.float16,weight_quantization=mode)
    torch.cuda.synchronize()
    allocated=torch.cuda.memory_allocated()-base
    load_peak=torch.cuda.max_memory_allocated()-base
    expected=7*len(model.model.layers)
    n4=sum(isinstance(m,Int4Linear) for m in model.modules())
    n8=sum(isinstance(m,Int8Linear) for m in model.modules())
    assert n4==(expected if mode=="int4" else 0)
    assert n8==(expected if mode=="int8" else 0)
    if model.config.tie_word_embeddings:
        assert model.lm_head.weight is model.model.embed_tokens.weight
    torch.cuda.reset_peak_memory_stats()
    results=[]
    for tokens in ids:
        x=torch.tensor([tokens],device="cuda",dtype=torch.long)
        logits=model(x)
        logits_cpu=logits.float().cpu()
        assert torch.isfinite(logits_cpu).all()
        results.append(logits_cpu)
        del logits,x
    torch.cuda.synchronize()
    report={"mode":mode,"group_size":group,"int4_layers":n4,"int8_layers":n8,
            "persistent_mib":allocated/2**20,"load_peak_mib":load_peak/2**20,
            "forward_peak_mib":(torch.cuda.max_memory_allocated()-base)/2**20}
    print(json.dumps(report),flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return results,report


def compare(ref,actual,ids):
    cos=[]; mae=[]; top1=0; overlap=[]; nll_ref=0.; nll_actual=0.; token_count=0
    for r,a,tokens in zip(ref,actual,ids):
        assert r.shape==a.shape
        cos.append(F.cosine_similarity(r,a,dim=-1).mean().item())
        mae.append((r-a).abs().mean().item())
        rr,aa=r[0,-1],a[0,-1]
        top1+=int(rr.argmax()==aa.argmax())
        overlap.append(len(set(rr.topk(5).indices.tolist())&set(aa.topk(5).indices.tolist())))
        if len(tokens)>1:
            target=torch.tensor(tokens[1:],dtype=torch.long)
            nll_ref+=F.cross_entropy(r[0,:-1],target,reduction="sum").item()
            nll_actual+=F.cross_entropy(a[0,:-1],target,reduction="sum").item()
            token_count+=len(tokens)-1
    return {"mean_logit_cosine":sum(cos)/len(cos),"mean_logit_mae":sum(mae)/len(mae),
            "last_token_top1_matches":top1,"prompts":len(ref),
            "mean_last_token_top5_overlap":sum(overlap)/len(overlap),
            "teacher_forced_nll_per_token_ref":nll_ref/max(token_count,1),
            "teacher_forced_nll_per_token_candidate":nll_actual/max(token_count,1),
            "teacher_forced_tokens":token_count}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--model-path",default=None)
    p.add_argument("--groups",type=int,nargs="+",choices=[32,64,128],default=[64,128])
    a=p.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    if a.model_path is None:
        from isocline_infer.server.config import ServerConfig
        a.model_path=ServerConfig().model_path
    # Isolate weight format: use ordinary model forward and no unrelated JITs.
    for flag in ("ISOCLINE_INFER_NATIVE_RMSNORM","ISOCLINE_INFER_FUSED_RESIDUAL_RMSNORM",
                 "ISOCLINE_INFER_FUSED_SWIGLU","ISOCLINE_INFER_NATIVE_PAGED_ATTENTION"):
        os.environ[flag]="0"
    from isocline_infer.models.tokenizer import Tokenizer
    tokenizer=Tokenizer(a.model_path)
    ids=[list(tokenizer.encode(prompt)) for prompt in PROMPTS]
    assert all(ids)
    fp,fp_stats=run(a.model_path,"fp16",ids)
    int8,int8_stats=run(a.model_path,"int8",ids)
    print(json.dumps({"comparison":"int8_vs_fp16",**compare(fp,int8,ids)}),flush=True)
    for group in dict.fromkeys(a.groups):
        int4,stats=run(a.model_path,"int4",ids,group)
        print(json.dumps({"comparison":"int4_vs_fp16","group_size":group,
                          "persistent_savings_vs_fp16_mib":fp_stats["persistent_mib"]-stats["persistent_mib"],
                          **compare(fp,int4,ids)}),flush=True)
        print(json.dumps({"comparison":"int4_vs_int8","group_size":group,
                          "persistent_savings_vs_int8_mib":int8_stats["persistent_mib"]-stats["persistent_mib"],
                          **compare(int8,int4,ids)}),flush=True)
        del int4
    print("ALL MODEL MODES COMPLETED; review similarity and NLL before native INT4 development",flush=True)


if __name__=="__main__":
    main()
