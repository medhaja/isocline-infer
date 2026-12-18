"""Compare actual engine vectorized FP16 decode against grouped INT8 routes."""
import argparse,json,math
import torch
from benchmarks.benchmark_int4_gemm_splitk import measure
from isocline_infer.config import ModelConfig
from isocline_infer.memory.paged_cache import PagedKVCache
from isocline_infer.memory.int8_paged_cache import Int8PagedKVCache
from isocline_infer.memory.int8_group_paged_cache import GroupInt8PagedKVCache
from isocline_infer.models.paged_attention import vectorized_decode_attention

def emit(**r):print(json.dumps(r,allow_nan=False),flush=True)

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
    original=Int8PagedKVCache(cfg,4096,16,"cuda")
    grouped={g:GroupInt8PagedKVCache(cfg,4096,16,"cuda",group_size=g) for g in (32,16)}
    n=65536
    slots=torch.arange(n,device="cuda")
    k=torch.randn(1,n,2,64,device="cuda",dtype=torch.float16).transpose(1,2)
    v=torch.randn_like(k)
    for c in (fp,original,*grouped.values()):c.write(0,slots,k,v)
    emit(stage="settings",gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
         comparator="actual vectorized_decode_attention",ops=a.ops,replays=a.replays,repeats=a.repeats)
    def time(fn):return measure(fn,a.ops,a.replays,a.repeats)
    count=0
    for b in (1,8,32):
        for width in (32,64,128,512,2048):
            slot=torch.randperm(n,device="cuda")[:b*width].contiguous()
            valid=torch.ones(b,width,device="cuda",dtype=torch.bool)
            q=torch.randn(1,b,14,64,device="cuda",dtype=torch.float16).transpose(1,2)
            meta=(slot,valid)
            f={"fp16_engine":lambda:vectorized_decode_attention(q,fp,0,meta),
               "int8_g64_native":lambda:original.native_decode(q,0,meta)}
            for g,c in grouped.items():
                f[f"int8_g{g}_native"]=lambda c=c:c.native_decode(q,0,meta)
                f[f"int8_g{g}_dense"]=lambda c=c:vectorized_decode_attention(q,c,0,meta)
            expected=f["fp16_engine"]().float()
            errors={}
            for name,fn in f.items():
                y=fn().float()
                delta=(y-expected).square().mean().sqrt()/expected.square().mean().sqrt().clamp_min(1e-12)
                rmse=delta.item()
                if not math.isfinite(rmse) or rmse>.03:raise RuntimeError(f"Quality gate failed {name}: {rmse}")
                errors[name]=rmse
            names=list(f);shift=count%len(names);names=names[shift:]+names[:shift]
            timings={name:time(f[name]) for name in names}
            if not all(math.isfinite(v) and v>0 for v in timings.values()):raise RuntimeError("Invalid timing")
            emit(stage="shape",batch=b,context=width,timings_us=timings,relative_rmse=errors,
                 fastest=min(timings,key=timings.get))
            count+=1
    emit(stage="summary",decode_shapes=count)
    print("ALL M3C ENGINE ROUTE BENCHMARK QUALITY CHECKS PASSED",flush=True)
if __name__=="__main__":main()
