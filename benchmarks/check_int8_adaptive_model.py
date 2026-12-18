"""Real-weight, full forward comparison; NOT an autoregressive/server benchmark."""
import argparse
import gc
import json
import os
import statistics

import torch
import torch.nn.functional as F
from isocline_infer.models.quantization import Int8Linear


@torch.inference_mode()
def run_mode(path, mode, backend, cases, repeats, iterations):
    from isocline_infer.models.weight_loader import load_model
    os.environ["ISOCLINE_INFER_INT8_BACKEND"]=backend
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    baseline=torch.cuda.memory_allocated()
    model=load_model(path,device="cuda",dtype=torch.float16,weight_quantization=mode)
    torch.cuda.synchronize()
    allocated=torch.cuda.memory_allocated()-baseline
    modules=[m for m in model.modules() if isinstance(m,Int8Linear)]
    active=sum(m.int8_backend=="adaptive" for m in modules)
    if mode=="int8":
        assert len(modules)==7*len(model.model.layers)
    if backend=="adaptive":
        assert active==len(modules)>0,"Adaptive GPU policy not activated"
    if model.config.tie_word_embeddings:
        assert model.lm_head.weight is model.model.embed_tokens.weight
    print(json.dumps({"mode":mode,"backend":backend,"persistent_allocated_delta_mib":allocated/2**20,
                      "quantized_layers":len(modules),"adaptive_layers":active}),flush=True)
    results={}
    times={}
    for batch,length in cases:
        rng=torch.Generator(device="cpu").manual_seed(1234)
        ids=torch.randint(0,model.config.vocab_size,(batch,length),generator=rng).cuda()
        for _ in range(3):
            logits=model(ids)
        torch.cuda.synchronize()
        samples=[]
        torch.cuda.reset_peak_memory_stats()
        for _ in range(repeats):
            start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(iterations):
                logits=model(ids)
            end.record()
            end.synchronize()
            samples.append(start.elapsed_time(end)/iterations)
        ms=statistics.median(samples)
        result=logits.float().cpu()
        assert torch.isfinite(result).all()
        results[batch,length]=result
        times[batch,length]=ms
        print(json.dumps({"mode":mode,"backend":backend,"batch":batch,"length":length,
                          "median_forward_ms":ms,"forward_peak_allocated_delta_mib":
                          (torch.cuda.max_memory_allocated()-baseline)/2**20}),flush=True)
        del logits,ids
    del modules,model
    gc.collect()
    torch.cuda.empty_cache()
    return results,times


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--model-path",default=None)
    p.add_argument("--repeats",type=int,default=3)
    p.add_argument("--iterations",type=int,default=5)
    a=p.parse_args()
    if min(a.repeats,a.iterations)<=0:
        p.error("positive repeat and iteration counts required")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    if a.model_path is None:
        from isocline_infer.server.config import ServerConfig
        a.model_path=ServerConfig().model_path
    # Match existing standalone reference benchmark, avoiding unrelated kernel
    # differences. This is a new process; server settings remain unchanged.
    for flag in ("ISOCLINE_INFER_NATIVE_RMSNORM","ISOCLINE_INFER_FUSED_RESIDUAL_RMSNORM",
                 "ISOCLINE_INFER_FUSED_SWIGLU","ISOCLINE_INFER_NATIVE_PAGED_ATTENTION"):
        os.environ[flag]="0"
    cases=[(1,1),(2,1),(4,1),(8,1),(16,1),(1,16),(2,16)]
    fp,ft=run_mode(a.model_path,"fp16","reference",cases,a.repeats,a.iterations)
    ref,rt=run_mode(a.model_path,"int8","reference",cases,a.repeats,a.iterations)
    native,nt=run_mode(a.model_path,"int8","adaptive",cases,a.repeats,a.iterations)
    for case in cases:
        x,y=ref[case],native[case]
        assert x.shape==y.shape==fp[case].shape
        d=y-x
        print(json.dumps({"batch":case[0],"length":case[1],
                          "fp16_over_adaptive":ft[case]/nt[case],
                          "reference_over_adaptive":rt[case]/nt[case],
                          "adaptive_vs_reference_logit_mae":d.abs().mean().item(),
                          "adaptive_vs_reference_logit_max":d.abs().max().item(),
                          "adaptive_vs_reference_logit_cosine":F.cosine_similarity(x,y,dim=-1).mean().item(),
                          "adaptive_vs_reference_top1_agreement":(x.argmax(-1)==y.argmax(-1)).float().mean().item(),
                          "adaptive_vs_fp16_top1_agreement":(fp[case].argmax(-1)==y.argmax(-1)).float().mean().item()}),flush=True)
    print("ALL THREE MODEL MODES COMPLETED; inspect logit metrics before server benchmarking",flush=True)


if __name__=="__main__":
    main()
