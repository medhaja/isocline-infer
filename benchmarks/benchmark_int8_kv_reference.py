"""INT8 KV reference storage/quality and graph-event benchmark, not server TPS."""
import argparse
import json
import math
import torch
from benchmarks.benchmark_int4_gemm_splitk import measure
from isocline_infer.memory.int8_kv_layout import Int8KVLayout
from isocline_infer.memory.int8_kv_reference import Int8PagedKVStorage,paged_slots,reference_gqa_decode

def emit(**r):print(json.dumps(r,allow_nan=False),flush=True)

def quality(actual,expected):
    a=actual.float();e=expected.float();delta=a-e
    rmse=(delta.square().mean().sqrt()/e.square().mean().sqrt().clamp_min(1e-12)).item()
    max_abs=delta.abs().max().item()
    if not math.isfinite(rmse) or rmse>.03:raise RuntimeError(f"INT8 quality gate failed: {rmse}")
    return dict(relative_rmse=rmse,max_abs=max_abs)

@torch.no_grad()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ops",type=int,default=2)
    p.add_argument("--replays",type=int,default=20)
    p.add_argument("--repeats",type=int,default=3)
    a=p.parse_args()
    if min(a.ops,a.replays,a.repeats)<1:p.error("positive timing options required")
    if not torch.cuda.is_available():raise RuntimeError("CUDA required")
    torch.manual_seed(812)
    def timing(fn):
        t=measure(fn,a.ops,a.replays,a.repeats)
        if not math.isfinite(t) or t<=0:raise RuntimeError("Invalid timing")
        return t
    props=torch.cuda.get_device_properties(0)
    emit(stage="settings",gpu=props.name,torch=str(torch.__version__),capability=list(torch.cuda.get_device_capability()),
         ops=a.ops,replays=a.replays,repeats=a.repeats,scale_dtype="float32",mode="reference")
    layout=Int8KVLayout(24,1024,16,2,64,32)
    before=torch.cuda.memory_allocated()
    cache=Int8PagedKVStorage(layout,"cuda");torch.cuda.synchronize()
    observed_int8=torch.cuda.memory_allocated()-before
    assert cache.memory_bytes==layout.int8_bytes
    del cache
    before=torch.cuda.memory_allocated()
    k=torch.empty(layout.data_shape,device="cuda",dtype=torch.float16);v=torch.empty_like(k)
    torch.cuda.synchronize()
    observed_fp16=torch.cuda.memory_allocated()-before
    assert (k.numel()+v.numel())*k.element_size()==layout.fp16_bytes
    del k,v
    emit(stage="memory",layers=24,num_blocks=1024,block_size=16,kv_heads=2,head_dim=64,scratch_slots=32,
         int8_payload_bytes=layout.int8_bytes,fp16_payload_bytes=layout.fp16_bytes,
         int8_allocated_delta=observed_int8,fp16_allocated_delta=observed_fp16,
         payload_reduction_pct=100*(1-layout.int8_bytes/layout.fp16_bytes))
    l=Int8KVLayout(1,4096,16,2,64);c=Int8PagedKVStorage(l,"cuda")
    k=torch.randn(l.physical_slots,2,64,device="cuda",dtype=torch.float16);v=torch.randn_like(k)
    all_slots=torch.arange(l.physical_slots,device="cuda")
    c.write_tokens(0,all_slots,k,v)
    # Reference write timing vs identical FP16 index_copy layout.
    fk=k.clone();fv=v.clone()
    for n in (1,8,32,128,256):
        slots=torch.randperm(l.physical_slots,device="cuda")[:n]
        x=k.index_select(0,slots);y=v.index_select(0,slots)
        def fpwrite():
            fk.index_copy_(0,slots,x);fv.index_copy_(0,slots,y)
        def qwrite():
            c.write_tokens(0,slots,x,y)
        qwrite()
        gotk,gotv=c.gather_tokens(0,slots,dtype=torch.float32)
        ek=quality(gotk,x);ev=quality(gotv,y)
        emit(stage="write",tokens=n,fp16_us=timing(fpwrite),int8_us=timing(qwrite),key_error=ek,value_error=ev)
    count=0
    for b in (1,8,32):
        for ctx in (128,512,2048):
            nblocks=ctx//l.block_size
            # Unique fragmented pages for each sequence, no artificially shared prefix.
            table=torch.randperm(l.num_blocks,device="cuda")[:b*nblocks].reshape(b,nblocks).int()
            lens=torch.full((b,),ctx,device="cuda",dtype=torch.int32)
            q=torch.randn(b,14,64,device="cuda",dtype=torch.float16)
            def fpdecode():
                slots,valid=paged_slots(table,lens,l.block_size,l.physical_blocks)
                return reference_gqa_decode(q,k[slots],v[slots],valid)
            def qdecode():
                return c.decode(0,q,table,lens)
            expected=fpdecode();actual=qdecode()
            e=quality(actual,expected)
            timings={}
            funcs={"fp16":fpdecode,"int8_reference":qdecode}
            order=("fp16","int8_reference") if count%2==0 else ("int8_reference","fp16")
            for key in order:timings[key]=timing(funcs[key])
            emit(stage="decode",batch=b,context=ctx,timings_us=timings,**e)
            count+=1
    emit(stage="summary",decode_shapes=count,write_shapes=5,
         note="Reference dense gather/dequantization; no server integration or throughput claim")
    print("ALL INT8 KV REFERENCE BENCHMARK QUALITY CHECKS PASSED",flush=True)
if __name__=="__main__":main()
