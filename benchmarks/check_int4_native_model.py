"""Real checkpoint: identical packed state, reference vs native eager model.

Not HTTP throughput or quantization quality relative to unquantized FP16.
All timing samples include CUDA synchronization and Python forward overhead.
"""
import argparse
import gc
import json
import os
import statistics
import time

import torch
import torch.nn.functional as F
from isocline_infer.models.int4_quantization import Int4Linear
from isocline_infer.models.int4_native_model import (
    NativeInt4Linear, enable_native_model_int4, prepare_int4_backend,
)


def emit(record):
    print(json.dumps(record,allow_nan=False),flush=True)


def sample(fn,repeats):
    # warm one independent invocation, then separately synchronize every trial
    y=fn()
    del y
    times=[]
    for _ in range(repeats):
        torch.cuda.synchronize()
        start=time.perf_counter()
        y=fn()
        torch.cuda.synchronize()
        times.append((time.perf_counter()-start)*1000)
        del y
    y=fn()
    result=y.detach().float().cpu()
    if not torch.isfinite(result).all():
        raise AssertionError("Nonfinite model logits")
    return result,statistics.median(times)


@torch.inference_mode()
def run(model,cases,repeats,mode):
    outputs={}
    for name,ids,next_ids in cases:
        if next_ids is None:
            fn=lambda:model(ids,last_token_only=True)
        else:
            # Rebuild a separate fixed prefill cache per backend.
            _,cache=model(ids,last_token_only=True,use_cache=True)
            fn=lambda:model(next_ids,past_key_values=cache,last_token_only=True,use_cache=True)[0]
        logits,ms=sample(fn,repeats)
        outputs[name]=(logits,ms)
        emit(dict(mode=mode,case=name,median_ms=ms,shape=list(logits.shape)))
        del fn
        if next_ids is not None:
            del cache
    return outputs


def compare(ref,native):
    ref_logits,ref_ms=ref
    logits,ms=native
    assert logits.shape==ref_logits.shape
    err=(logits-ref_logits).square().mean().sqrt()/ref_logits.square().mean().sqrt().clamp_min(1e-12)
    cos=F.cosine_similarity(ref_logits,logits,dim=-1).min().item()
    top1=(ref_logits.argmax(-1)==logits.argmax(-1)).float().mean().item()
    return dict(relative_rmse=err.item(),min_logit_cosine=cos,top1_fraction=top1,
                ref_ms=ref_ms,native_ms=ms,reference_over_native=ref_ms/ms)


@torch.no_grad()
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--model-path",default=None)
    p.add_argument("--profile",default="int4_dispatch_sm86_g64.json")
    p.add_argument("--repeats",type=int,default=3)
    a=p.parse_args()
    if a.repeats<1: p.error("positive repeats required")
    if not torch.cuda.is_available(): raise RuntimeError("CUDA required")
    if a.model_path is None:
        from isocline_infer.server.config import ServerConfig
        a.model_path=ServerConfig().model_path
    # Existing model implementations may have independent native flags.
    # Isolate INT4 projection behavior, not paged/graph serving yet.
    for flag in ("ISOCLINE_INFER_NATIVE_RMSNORM","ISOCLINE_INFER_FUSED_RESIDUAL_RMSNORM",
                 "ISOCLINE_INFER_FUSED_SWIGLU","ISOCLINE_INFER_NATIVE_PAGED_ATTENTION"):
        os.environ[flag]="0"
    os.environ["ISOCLINE_INFER_INT4_BACKEND"]="reference"
    os.environ["ISOCLINE_INFER_INT4_GROUP_SIZE"]="64"
    os.environ["ISOCLINE_INFER_INT8_BACKEND"]="reference"
    from isocline_infer.models.weight_loader import load_model
    from isocline_infer.models.tokenizer import Tokenizer
    tokenizer=Tokenizer(a.model_path)
    source=list(tokenizer.encode("GPU inference engines use batching, cache reuse and efficient matrix operations to generate text. "))
    if not source: raise RuntimeError("No tokenizer input")
    def ids(b,t):
        tokens=(source*((b*t+len(source)-1)//len(source)))[:b*t]
        return torch.tensor(tokens,device="cuda",dtype=torch.long).view(b,t)

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    base=torch.cuda.memory_allocated()
    model=load_model(a.model_path,device="cuda",dtype=torch.float16,weight_quantization="int4")
    tied=model.config.tie_word_embeddings
    assert not tied or model.lm_head.weight is model.model.embed_tokens.weight
    expected=7*len(model.model.layers)
    ref_modules=[m for m in model.modules() if isinstance(m,Int4Linear)]
    assert len(ref_modules)==expected and not any(isinstance(m,NativeInt4Linear) for m in ref_modules)
    del ref_modules
    state_before={k:(v.data_ptr(),v.shape,v.dtype) for k,v in model.state_dict().items()}
    cases=[(f"forward_b{b}_t{t}",ids(b,t),None)
           for b,t in [(1,1),(4,1),(8,1),(1,16),(1,65),(1,128)]]
    cases += [(f"cached_decode_b{b}_ctx16",ids(b,16),ids(b,1)) for b in (1,4,8)]
    storage_before=torch.cuda.memory_allocated()-base
    emit(dict(expected_int4_projections=expected,checkpoint=a.model_path,
              reference_model_and_case_inputs_allocated_mib=storage_before/2**20))
    reference=run(model,cases,a.repeats,"reference")
    dispatch=prepare_int4_backend("cuda",torch.float16,64,backend="adaptive",profile_path=a.profile)
    assert enable_native_model_int4(model,dispatch)==expected
    assert sum(isinstance(m,NativeInt4Linear) for m in model.modules())==expected
    assert not tied or model.lm_head.weight is model.model.embed_tokens.weight
    state_after={k:(v.data_ptr(),v.shape,v.dtype) for k,v in model.state_dict().items()}
    assert state_before==state_after,"Native activation changed packed storage or state_dict"
    gc.collect()
    torch.cuda.synchronize()
    emit(dict(native_projections=expected,identical_state_storage=True,
              native_model_and_case_inputs_allocated_mib=(torch.cuda.memory_allocated()-base)/2**20))
    actual=run(model,cases,a.repeats,"native")
    failures=[]
    for name,_,_ in cases:
        result=compare(reference[name],actual[name])
        emit(dict(comparison=name,**result))
        # Guard cumulative kernel parity, not exact token equality for ties.
        if result["relative_rmse"]>.02 or result["min_logit_cosine"]<.999:
            failures.append(name)
    if failures:
        raise AssertionError(f"Full-model logit parity gate failed: {failures}")
    print("ALL INT4 NATIVE MODEL PARITY CHECKS PASSED",flush=True)


if __name__=="__main__":
    main()
