"""24-layer attention step benchmark, same logical slot layout and mask.

Microbenchmark only. Uses synthetic FP16 activations, separate physical cache
for each layer, graph replay across all 24 layers and bracketed references.
"""
import argparse
import json
import math
import os
from pathlib import Path
import statistics
import sys

from benchmarks.run_gpu_roofline import event_timings,gpu_snapshot

DEFAULT_SHAPES=("1x64","1x256","4x128","4x256","16x128","16x256","32x128","32x256","32x512")


def parse_shapes(values):
    result=[]
    for v in values:
        b,w=map(int,v.split("x"))
        if not 1<=b<=32 or not 16<=w<=512 or b*((w+15)//16)>1024:
            raise ValueError("Shape outside 16K physical cache")
        result.append((b,w))
    if not result or len(set(result))!=len(result):
        raise ValueError("Require unique shapes")
    return result


def physical_metadata(torch,b,w,*,ragged=True,seed=31,blocks=1024,block_size=16):
    # Independent physical pages; shuffled page order, contiguous slots
    # inside each page. Pad by repeating the first valid slot like executor.
    n=(w+block_size-1)//block_size
    if b*n>blocks: raise ValueError("Insufficient physical pages")
    gen=torch.Generator().manual_seed(seed)
    pages=torch.randperm(blocks,generator=gen)[:b*n].reshape(b,n)
    slots=(pages[:,:,None]*block_size+torch.arange(block_size)[None,None,:]).reshape(b,-1)[:,:w]
    if ragged:
        lo=max(1,w//2+1)
        hi=min(w,max(lo,w*5//8))
        lengths=torch.randint(lo,hi+1,(b,),generator=gen)
    else:
        lengths=torch.full((b,),w,dtype=torch.long)
    valid=torch.arange(w)[None,:]<lengths[:,None]
    slots=torch.where(valid,slots,slots[:,:1]).flatten().contiguous()
    return slots.cuda(),valid.cuda(),lengths.tolist()


class SyntheticCache:
    def __init__(self,k,v):
        self.keys,self.values=k,v
    def gather(self,layer_idx,slots):
        return (self.keys[layer_idx].index_select(0,slots).transpose(0,1).unsqueeze(0),
                self.values[layer_idx].index_select(0,slots).transpose(0,1).unsqueeze(0))


def attention_from_gather(torch,q,k,v,valid):
    b,w=valid.shape
    queries=q.permute(2,1,0,3).reshape(b,2,7,1,64)
    scores=torch.einsum("bhgtd,bhsd->bhgts",queries,k)/8.0
    scores=scores.masked_fill(~valid[:,None,None,None,:],float("-inf"))
    probs=torch.softmax(scores.float(),dim=-1).to(q.dtype)
    out=torch.einsum("bhgts,bhsd->bhgtd",probs,v)
    return out.reshape(b,14,1,64).permute(2,1,0,3)


def reference_gather(cache,layer,slots,b,w):
    k,v=cache.gather(layer,slots)
    return (k.reshape(2,b,w,64).permute(1,0,2,3),
            v.reshape(2,b,w,64).permute(1,0,2,3))


def errors(torch,ref,actual):
    if ref.shape!=actual.shape or not bool(torch.isfinite(actual).all() & torch.isfinite(ref).all()):
        raise ValueError("Invalid/nonfinite attention")
    a,r=actual.float(),ref.float()
    diff=a-r
    rmse=float((diff.square().mean()/r.square().mean().clamp_min(1e-12)).sqrt().item())
    return dict(exact=bool(torch.equal(ref,actual)),relative_rmse=rmse,max_abs=float(diff.abs().max().item()))


def paired_summary(before,after,candidate):
    a,b=before["median_ms"],after["median_ms"]
    ref=statistics.median(before["samples_ms"]+after["samples_ms"])
    return dict(reference_ms=ref,reference_drift=abs(a-b)/a,
                stable=abs(a-b)/a<=.10,speedup=ref/candidate["median_ms"])


def run(args,shapes):
    import torch
    import triton
    from isocline_infer.models.paged_attention import vectorized_decode_attention
    from isocline_infer.kernels.paired_kv_gather import gather_pair,direct_gqa
    if torch.cuda.get_device_capability(0)!=(8,6):
        raise RuntimeError("SM86 GPU required")
    torch.manual_seed(41)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    # Layer-specific cache traffic, not repeatedly reading a single layer.
    # Approx. 192 MiB K+V for 24 layers on this geometry.
    meta=dict(schema=1,scope="synthetic FP16 decode attention; 24-layer cache sweep not HTTP",
              gpu=torch.cuda.get_device_name(0),torch=str(torch.__version__),triton=triton.__version__,
              layers=args.layers,complete=False,gpu_before=gpu_snapshot(),rows=[])
    args.output.parent.mkdir(parents=True,exist_ok=True)
    def save(): args.output.write_text(json.dumps(meta,indent=2,allow_nan=False)+"\n")
    save()
    try:
        with torch.inference_mode():
            cache=SyntheticCache(torch.randn(args.layers,16384,2,64,device="cuda",dtype=torch.float16),
                                 torch.randn(args.layers,16384,2,64,device="cuda",dtype=torch.float16))
            for b,w in shapes:
                slots,valid,lengths=physical_metadata(torch,b,w)
                # Q layout matches projection transpose / RoPE.
                q=torch.randn(args.layers,b,14,64,device="cuda",dtype=torch.float16).permute(0,2,1,3).unsqueeze(1)
                def reference(layer):
                    return vectorized_decode_attention(q[layer],cache,layer,(slots,valid))
                def step(fn):
                    def call():
                        out=None
                        for layer in range(args.layers):
                            out=fn(layer)
                        return out
                    return call
                def times(fn,label):
                    return {mode:event_timings(torch,step(fn),args.repeats,samples=3,
                                graph=mode=="graph",label=f"{b}x{w}_{label}_{mode}")
                            for mode in ("eager","graph")}
                row=dict(rows=b,width=w,valid_lengths=lengths,variants=[])
                row["reference_before"]=times(reference,"reference_before")
                refs={layer:reference(layer) for layer in {0,args.layers-1}}
                gather_only=(b,w)==(32,256)
                if gather_only:
                    row["gather_reference_before"]=times(
                        lambda layer:reference_gather(cache,layer,slots,b,w),"gather_reference_before")
                # Same data, same math. One launch for K/V, plus optional
                # head-major output to reduce/move downstream layout copies.
                for hm in (False,True):
                    for br in (4,8,16,32):
                        def candidate(layer):
                            k,v=gather_pair(cache.keys[layer],cache.values[layer],slots,b,w,
                                            head_major=hm,block_rows=br)
                            return attention_from_gather(torch,q[layer],k,v,valid)
                        for layer in refs:
                            a=gather_pair(cache.keys[layer],cache.values[layer],slots,b,w,head_major=hm,block_rows=br)
                            ref=reference_gather(cache,layer,slots,b,w)
                            if not all(torch.equal(x,y) for x,y in zip(a,ref)):
                                raise RuntimeError("Paired gather must preserve all FP16 cache values")
                        quality=[errors(torch,ref,candidate(layer)) for layer,ref in refs.items()]
                        if any(v["relative_rmse"]>.002 for v in quality):
                            raise RuntimeError(f"Gather attention numerical drift {quality}")
                        variant=dict(kind="gather_head_major" if hm else "gather_token_major",
                            block_rows=br,gather_exact=True,quality=quality,
                            timings=times(candidate,f"gather_{hm}_{br}"))
                        if gather_only:
                            variant["gather_timings"]=times(lambda layer:gather_pair(
                                cache.keys[layer],cache.values[layer],slots,b,w,head_major=hm,block_rows=br),
                                f"gather_only_{hm}_{br}")
                        row["variants"].append(variant)
                for warps in (4,8):
                    def candidate(layer):
                        return direct_gqa(q[layer],cache.keys[layer],cache.values[layer],slots,valid,warps=warps)
                    try:
                        _,handle=direct_gqa(q[0],cache.keys[0],cache.values[0],slots,valid,warps=warps,return_kernel=True)
                    except Exception as exc:
                        if type(exc).__name__!="OutOfResources":
                            raise
                        row["variants"].append(dict(kind="direct_gqa",warps=warps,numerical_gate=False,
                                                    resource_error=repr(exc)))
                        continue
                    mma="mma.sync" in handle.asm.get("ptx","")
                    quality=[errors(torch,ref,candidate(layer)) for layer,ref in refs.items()]
                    passed=mma and all(v["relative_rmse"]<=.002 and v["max_abs"]<=.02 for v in quality)
                    variant=dict(kind="direct_gqa",warps=warps,tensor_core_ptx=mma,quality=quality,numerical_gate=passed)
                    if passed:
                        variant["timings"]=times(candidate,f"direct_{warps}")
                    row["variants"].append(variant)
                row["reference_after"]=times(reference,"reference_after")
                if gather_only:
                    row["gather_reference_after"]=times(
                        lambda layer:reference_gather(cache,layer,slots,b,w),"gather_reference_after")
                for v in row["variants"]:
                    if "timings" in v:
                        v["comparison"]={mode:paired_summary(row["reference_before"][mode],
                            row["reference_after"][mode],v["timings"][mode]) for mode in ("eager","graph")}
                    if "gather_timings" in v:
                        v["gather_comparison"]={mode:paired_summary(row["gather_reference_before"][mode],
                            row["gather_reference_after"][mode],v["gather_timings"][mode])
                            for mode in ("eager","graph")}
                meta["rows"].append(row)
                print(json.dumps(row),flush=True)
                save()
        meta["complete"]=True
    except Exception as exc:
        meta["error"]=repr(exc)
        raise
    finally:
        meta["gpu_after"]=gpu_snapshot()
        save()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--shapes",nargs="+",default=DEFAULT_SHAPES)
    p.add_argument("--layers",type=int,default=24)
    p.add_argument("--repeats",type=int,default=10)
    args=p.parse_args()
    if sys.platform!="linux" or args.output.exists() or not 1<=args.layers<=24 or not 1<=args.repeats<=100:
        p.error("Linux, fresh output, 1-24 layers and valid repeats required")
    os.environ["MKL_THREADING_LAYER"]="GNU"
    os.environ.pop("MKL_SERVICE_FORCE_INTEL",None)
    os.environ["ISOCLINE_INFER_ATTENTION_PRECISION"]="legacy"
    run(args,parse_shapes(args.shapes))


if __name__=="__main__":
    main()
