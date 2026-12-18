"""Time eager reference write+decode; report quantization drift and pool accounting."""
import argparse
import json
import torch
from isocline_infer.config import ModelConfig
from isocline_infer.memory.paged_cache import PagedKVCache
from isocline_infer.memory.packed_kv_reference import FORMATS, PackedKVLayout, PackedKVReferenceCache
from isocline_infer.models.paged_attention import vectorized_decode_attention

def emit(**fields):
    print(json.dumps(fields, allow_nan=False), flush=True)

def timed(fn, iters):
    for _ in range(5):fn()
    a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(iters):fn()
    b.record();b.synchronize()
    return a.elapsed_time(b)*1000/iters

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--iters",type=int,default=20)
    a=p.parse_args()
    if a.iters<1:p.error("iters must be positive")
    torch.manual_seed(429)
    cfg=ModelConfig(num_hidden_layers=1)
    for mode,(k,v,g) in FORMATS.items():
        l=PackedKVLayout(24,1024,16,2,64,32,key_bits=k,value_bits=v,group_size=g)
        emit(stage="layout",mode=mode,packed_mib=l.packed_bytes/2**20,
             fp16_mib=l.fp16_bytes/2**20,savings_pct=100*(1-l.packed_bytes/l.fp16_bytes))
    for batch,width in [(1,32),(1,512),(8,128),(8,512),(32,64),(32,512),(32,2048)]:
        n=batch*width
        slots=torch.arange(n,device="cuda")
        valid=torch.ones(batch,width,device="cuda",dtype=torch.bool)
        valid[::2,max(1,width//2):]=False
        q=torch.randn(1,14,batch,64,device="cuda",dtype=torch.float16)
        k=torch.randn(1,2,n,64,device="cuda",dtype=torch.float16)
        v=torch.randn_like(k)
        updates=torch.arange(batch,device="cuda")*width
        nk=k.index_select(2,updates);nv=v.index_select(2,updates)
        ref=None
        for mode in ["fp16",*FORMATS]:
            c=(PagedKVCache(cfg,(n+15)//16,16) if mode=="fp16" else
                PackedKVReferenceCache(cfg,(n+15)//16,16,mode=mode))
            c.write(0,slots,k,v)
            def decode():
                if mode=="fp16":return vectorized_decode_attention(q,c,0,(slots,valid))
                return c.native_decode(q,0,(slots,valid))
            def write():
                c.write(0,updates,nk,nv)
            out=decode()
            if not torch.isfinite(out).all():raise RuntimeError("Nonfinite attention")
            if mode=="fp16":ref=out.float()
            error=((out.float()-ref).square().mean().sqrt()/ref.square().mean().sqrt().clamp_min(1e-8)).item()
            emit(stage="shape",mode=mode,batch=batch,context=width,write_us=timed(write,a.iters),
                 decode_us=timed(decode,a.iters),relative_attention_rmse=error,pool_mib=c.memory_mib)
            del c,out
    print("M4A REFERENCE BENCHMARK COMPLETED (quality gate is separate)",flush=True)
if __name__=="__main__":main()
