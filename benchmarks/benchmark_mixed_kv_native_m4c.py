"""Graph-timed engine routes and native write comparison; report quantization error separately."""
import argparse,json,math
import torch
from benchmarks.benchmark_int4_gemm_splitk import measure
from isocline_infer.config import ModelConfig
from isocline_infer.memory.paged_cache import PagedKVCache
from isocline_infer.memory.int8_group_paged_cache import GroupInt8PagedKVCache
from isocline_infer.memory.mixed_kv_native_cache import NativeMixedKVCache,MODE
from isocline_infer.memory.mixed_kv_reference import MixedKVReferenceCache
from isocline_infer.memory.int8_kv_reference import reference_gqa_decode
from isocline_infer.models.paged_attention import vectorized_decode_attention

def emit(**r):print(json.dumps(r,allow_nan=False),flush=True)
def error(a,b):
    return ((a.float()-b.float()).square().mean().sqrt()/b.float().square().mean().sqrt().clamp_min(1e-12)).item()

@torch.no_grad()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ops",type=int,default=2)
    p.add_argument("--replays",type=int,default=30)
    p.add_argument("--repeats",type=int,default=5)
    a=p.parse_args()
    if min(a.ops,a.replays,a.repeats)<1:p.error("Positive timing options required")
    torch.manual_seed(812)
    cfg=ModelConfig(num_hidden_layers=1)
    fp=PagedKVCache(cfg,4096,16,"cuda")
    i8=GroupInt8PagedKVCache(cfg,4096,16,"cuda",group_size=32,decode_backend="native")
    mixed=NativeMixedKVCache(cfg,4096,16,"cuda",decode_backend="native")
    ref=MixedKVReferenceCache(cfg,4096,16,"cuda",mode=MODE)
    n=65536;slots=torch.arange(n,device="cuda")
    k=torch.randn(1,n,2,64,device="cuda",dtype=torch.float16).transpose(1,2);v=torch.randn_like(k)
    for c in (fp,i8,mixed,ref):c.write(0,slots,k,v)
    def time(fn):return measure(fn,a.ops,a.replays,a.repeats)
    count=0
    for b in (1,8,32):
        for width in (32,64,128,512,2048):
            slot=torch.randperm(n,device="cuda")[:b*width].contiguous()
            valid=torch.ones(b,width,device="cuda",dtype=torch.bool)
            q=torch.randn(1,b,14,64,device="cuda",dtype=torch.float16).transpose(1,2)
            meta=(slot,valid)
            f={"fp16_engine":lambda:vectorized_decode_attention(q,fp,0,meta),
               "int8_g32_native":lambda:i8.native_decode(q,0,meta),
               "mixed_native":lambda:mixed.native_decode(q,0,meta),
               "mixed_dense":lambda:vectorized_decode_attention(q,mixed,0,meta),
               "mixed_reference":lambda:ref.native_decode(q,0,meta)}
            kk,vv=mixed._storage.gather_tokens(0,slot.reshape(b,width))
            oracle=reference_gqa_decode(q[0].transpose(0,1),kk,vv,valid).transpose(0,1).unsqueeze(0)
            base=f["fp16_engine"]()
            errors={name:error(fn(),base) for name,fn in f.items()}
            parity=error(f["mixed_native"](),oracle)
            if not math.isfinite(parity) or parity>.002:
                raise RuntimeError(f"Native attention parity failed: {parity}")
            names=list(f);shift=count%len(names);names=names[shift:]+names[:shift]
            timings={name:time(f[name]) for name in names}
            if not all(math.isfinite(v) and v>0 for v in timings.values()):raise RuntimeError("Invalid timing")
            emit(stage="decode",batch=b,context=width,timings_us=timings,
                 relative_rmse_vs_fp16=errors,native_rmse_vs_same_packed_oracle=parity,
                 fastest=min(timings,key=timings.get))
            count+=1
        update=torch.arange(b,device="cuda")
        nk=k[:,:,:b,:];nv=v[:,:,:b,:]
        emit(stage="write",batch=b,timings_us={
            "fp16":time(lambda:fp.write(0,update,nk,nv)),
            "int8_g32_native":time(lambda:i8.write(0,update,nk,nv)),
            "mixed_native":time(lambda:mixed.write(0,update,nk,nv)),
            "mixed_reference":time(lambda:ref.write(0,update,nk,nv))})
    emit(stage="summary",decode_shapes=count)
    print("ALL M4C NATIVE ATTENTION PARITY CHECKS PASSED",flush=True)
if __name__=="__main__":main()
