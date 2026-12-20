"""Compare exact G16 native/DP4A kernels with tuned W8A8 and G16 reference."""
import gc
import math

from benchmarks.run_real_w4a8 import main,baseline_tile,packed_reference,projection_error
from benchmarks.run_real_w8a8_gemm import bitwise
from benchmarks.run_gpu_roofline import event_timings,gpu_snapshot
from benchmarks.run_paired_kv_gather import paired_summary
from isocline_infer.kernels.w4a8_g16_native import variants


def rank(sweeps):
    if len(sweeps)!=2 or set(sweeps[0]["candidates"])!=set(sweeps[1]["candidates"]):
        raise ValueError("Require two matching G16 sweeps")
    out=[]
    for name in sweeps[0]["candidates"]:
        rows=[s["candidates"][name] for s in sweeps]
        if any(r.get("status")!="ok" or r.get("kernel_exact") is not True
               or not r.get("vs_w8",{}).get("stable") or not r.get("vs_ref",{}).get("stable") for r in rows):
            continue
        gains=[r["vs_w8"]["speedup"] for r in rows]
        ref=[r["vs_ref"]["speedup"] for r in rows]
        if all(math.isfinite(x) and x>1.05 for x in gains+ref):
            out.append(dict(candidate=name,variant=rows[0]["variant"],
                            min_speedup=min(gains),speedups=gains,min_ref_speedup=min(ref),ref_speedups=ref))
    return sorted(out,key=lambda r:r["min_speedup"],reverse=True)


def benchmark_case(torch,kind,m,mod,packed,scales,g,panels,repeats,update):
    from isocline_infer.kernels.w8a8_triton import linear as w8linear
    from isocline_infer.kernels.w4a8_triton import linear as reflinear
    from isocline_infer.kernels.w4a8_g16_native import pack_weights,linear,load_extension
    if kind!="head" or g!=16 or m not in (1,16,32):
        raise ValueError("G16 head preflight requires M=1/16/32")
    ext=load_extension()
    qw,sw,inv=mod.w8a8_weight,mod.w8a8_scales,mod.w8a8_inverse
    n,k=qw.shape
    bt=baseline_tile(kind,m,k,n)
    if bt is None:
        raise ValueError("Missing tuned W8A8 reference")
    rt=(16 if m<=16 else 32,64,32,4,2)
    native=pack_weights(packed,scales)
    def w8(x): return w8linear(x,qw,sw,tile=bt,inverse_scale=inv)
    def reference(x): return reflinear(x,packed,scales,group_size=16,tile=rt,inverse_scale=inv)
    refs=[w8(x) for x in panels]
    exacts=[reference(x) for x in panels]
    idx=torch.arange(min(n,512),device=qw.device)*n//min(n,512)
    sm=min(m,8)
    oracles=[packed_reference(torch,x[:sm].contiguous(),packed,scales,16,inv,idx) for x in panels]
    if not all(bitwise(torch,y[:sm].index_select(1,idx),r) for y,r in zip(exacts,oracles)):
        raise RuntimeError("G16 reference arithmetic mismatch")
    vc={f"{e}_w{w}_n{nt}_m{mt}":(e,w,nt,mt) for e,w,nt,mt in variants(m)}
    w8bytes=qw.numel()*qw.element_size()+sw.numel()*sw.element_size()
    w4bytes=native.numel()*native.element_size()
    if w4bytes!=packed.numel()*packed.element_size()+scales.numel()*scales.element_size():
        raise RuntimeError("G16 packing storage mismatch")
    result=dict(kind=kind,M=m,K=k,N=n,group_size=16,reference_tile=bt,g16_reference_tile=rt,
                weight_bytes_w8=w8bytes,weight_bytes_w4=w4bytes,weight_compression=w8bytes/w4bytes,
                extension=ext.__file__,sweeps=[],gpu_before=gpu_snapshot())
    for si,order in enumerate((list(vc),list(reversed(vc)))):
        x=panels[si]
        sweep=dict(w8_before=event_timings(torch,lambda:w8(x),repeats,graph=True),
                   ref_before=event_timings(torch,lambda:reference(x),repeats,graph=True),candidates={})
        for name in order:
            variant=vc[name]
            row=dict(variant=variant,status="pending")
            def fn(p): return linear(p,native,variant=variant,inverse_scale=inv)
            try:
                full,ind,errors=[],[],[]
                for p,e,w,o in zip(panels,exacts,refs,oracles):
                    got=fn(p)
                    full.append(bitwise(torch,got,e))
                    ind.append(bitwise(torch,got[:sm].index_select(1,idx),o))
                    errors.append(projection_error(torch,w,got,kind))
                    del got
                row.update(kernel_exact=all(full) and all(ind),exact_full_panels=full,exact_oracle_panels=ind,
                           oracle_rows=sm,oracle_columns=len(idx),projection_error=errors)
                if row["kernel_exact"]:
                    row["timing"]=event_timings(torch,lambda:fn(x),repeats,graph=True,label=name)
                    row["status"]="ok"
                else:
                    row["status"]="math_failed"
            except Exception as e:
                torch.cuda.synchronize()
                row.update(status="unavailable",error=repr(e))
            sweep["candidates"][name]=row
            print(kind,m,name,row["status"],row.get("timing",{}).get("median_ms"),flush=True)
            gc.collect()
        sweep["ref_after"]=event_timings(torch,lambda:reference(x),repeats,graph=True)
        sweep["w8_after"]=event_timings(torch,lambda:w8(x),repeats,graph=True)
        for row in sweep["candidates"].values():
            if row["status"]=="ok":
                row["vs_w8"]=paired_summary(sweep["w8_before"],sweep["w8_after"],row["timing"])
                row["vs_ref"]=paired_summary(sweep["ref_before"],sweep["ref_after"],row["timing"])
        result["sweeps"].append(sweep)
        update(result)
    result["ranked"]=rank(result["sweeps"])
    result["gpu_after"]=gpu_snapshot()
    return result


if __name__=="__main__":
    main(benchmark=benchmark_case,default_cases=("head:1","head:16","head:32"),
         groups=(16,),scope="G16 native packed Tensor Core/DP4A head preflight; no serving TPS")
