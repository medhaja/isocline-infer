"""Graph-event native INT8 KV vs reference INT8 and FP16 dense reference."""
import argparse
import json
import math
import torch
from benchmarks.benchmark_int4_gemm_splitk import measure
from isocline_infer.kernels import int8_kv_native as native
from isocline_infer.memory.int8_kv_layout import Int8KVLayout
from isocline_infer.memory.int8_kv_reference import Int8PagedKVStorage,reference_gqa_decode

def emit(**r):print(json.dumps(r,allow_nan=False),flush=True)

def error(a,b):
    a,b=a.float(),b.float()
    rmse=((a-b).square().mean().sqrt()/b.square().mean().sqrt().clamp_min(1e-12)).item()
    return dict(relative_rmse=rmse,max_abs=(a-b).abs().max().item())

@torch.no_grad()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ops",type=int,default=2)
    p.add_argument("--replays",type=int,default=30)
    p.add_argument("--repeats",type=int,default=5)
    p.add_argument("--fp16-native",action="store_true",help="Additionally benchmark existing native FP16 V1/V2")
    a=p.parse_args()
    if min(a.ops,a.replays,a.repeats)<1:p.error("Positive timing settings required")
    native.load_extension()
    if a.fp16_native:
        from isocline_infer.kernels import native_paged_attention,native_paged_attention_v2
        f1=native_paged_attention.load_extension();f2=native_paged_attention_v2.load_extension()
    torch.manual_seed(812)
    props=torch.cuda.get_device_properties(0)
    emit(stage="settings",gpu=props.name,torch=str(torch.__version__),ops=a.ops,replays=a.replays,repeats=a.repeats,fp16_native=a.fp16_native)
    l=Int8KVLayout(1,4096,16,2,64)
    c=Int8PagedKVStorage(l,"cuda")
    k=torch.randn(l.physical_slots,2,64,device="cuda",dtype=torch.float16)
    v=torch.randn_like(k)
    fk=k.clone();fv=v.clone()
    def write(slots,x,y):
        native.write(x,y,slots,c.keys[0],c.values[0],c.key_scales[0],c.value_scales[0])
    write(torch.arange(l.physical_slots,device="cuda"),k.transpose(0,1).unsqueeze(0),v.transpose(0,1).unsqueeze(0))
    def timings(funcs,shift=0):
        names=list(funcs)
        names=names[shift%len(names):]+names[:shift%len(names)]
        times={name:measure(funcs[name],a.ops,a.replays,a.repeats) for name in names}
        if not all(math.isfinite(t) and t>0 for t in times.values()):raise RuntimeError("Invalid timing")
        return times
    for i,n in enumerate((1,8,32,128,256)):
        slots=torch.randperm(l.physical_slots,device="cuda")[:n]
        x=k[slots];y=v[slots]
        x4=x.transpose(0,1).unsqueeze(0);y4=y.transpose(0,1).unsqueeze(0)
        def fpwrite():fk.index_copy_(0,slots,x);fv.index_copy_(0,slots,y)
        def refwrite():c.write_tokens(0,slots,x,y)
        def nativewrite():write(slots,x4,y4)
        nativewrite()
        actual=c.gather_tokens(0,slots,dtype=torch.float32)
        e=[error(t,w) for t,w in zip(actual,(x,y))]
        if max(r["relative_rmse"] for r in e)>.015:raise RuntimeError("Native write quality gate failed")
        t=timings(dict(fp16=fpwrite,int8_reference=refwrite,int8_native=nativewrite),i)
        emit(stage="write",tokens=n,timings_us=t,reference_speedup=t["int8_reference"]/t["int8_native"],key_error=e[0],value_error=e[1])
    count=0
    for b in (1,8,32):
        for width in (32,64,128,512,2048):
            slots=torch.randperm(l.physical_slots,device="cuda")[:b*width].reshape(b,width)
            valid=torch.ones_like(slots,dtype=torch.bool)
            q=torch.randn(b,14,64,device="cuda",dtype=torch.float16)
            q4=q.transpose(0,1).unsqueeze(0)
            flat=slots.reshape(-1)
            def fp():
                return reference_gqa_decode(q,k[slots],v[slots],valid)
            def ref():
                kk,vv=c.gather_tokens(0,slots,dtype=torch.float32)
                return reference_gqa_decode(q,kk,vv,valid)
            def opt():
                return native.decode(q4,c.keys[0],c.values[0],c.key_scales[0],c.value_scales[0],flat,valid)[0].transpose(0,1)
            expected=ref();actual=opt()
            torch.testing.assert_close(actual,expected,atol=.001,rtol=.003)
            e=error(actual,fp())
            if e["relative_rmse"]>.03:raise RuntimeError("Native decode quality gate failed")
            funcs={"fp16_reference":fp,"int8_reference":ref,"int8_native":opt}
            if a.fp16_native:
                f=f1 if width<=64 else f2
                def fp_native():
                    return f.forward(q4,k.view(l.data_shape[1:]),v.view(l.data_shape[1:]),flat,valid)[0].transpose(0,1)
                torch.testing.assert_close(fp_native(),fp(),atol=.002,rtol=.004)
                funcs["fp16_native"]=fp_native
            t=timings(funcs,count)
            emit(stage="decode",batch=b,context=width,timings_us=t,reference_speedup=t["int8_reference"]/t["int8_native"],fp16_reference_speedup=t["fp16_reference"]/t["int8_native"],**e)
            count+=1
    emit(stage="summary",write_shapes=5,decode_shapes=count)
    print("ALL M3B NATIVE INT8 KV KERNEL QUALITY CHECKS PASSED",flush=True)
if __name__=="__main__":main()
