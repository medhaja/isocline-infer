"""G32 MLP decode preflight on real layer-12 weights and activation panels.

Measure the actual decode projection path, including gate/up SwiGLU.
Test the alternative FP16 path as another speed control at W8A8 widths.
No model-quality or end-to-end serving claim.
"""
import gc
import math

from benchmarks.run_real_w4a8 import main, baseline_tile, packed_reference, projection_error
from benchmarks.run_real_w8a8_gemm import bitwise
from benchmarks.run_gpu_roofline import event_timings,gpu_snapshot
from benchmarks.run_paired_kv_gather import paired_summary
from isocline_infer.kernels.w4a8_g32_native import variants

GEOMETRY={"gate_up":(896,9728),"down":(4864,896)}
WIDTHS=(1,4,16,32)
CASES=tuple(f"{kind}:{m}" for kind in GEOMETRY for m in WIDTHS)


def active_control(kind,m):
    if kind not in GEOMETRY or m not in WIDTHS:
        raise ValueError("Unsupported MLP shape")
    return "w8" if kind=="gate_up" and m>=16 else "fp16"


def rank(sweeps,control):
    if control not in ("fp16","w8") or len(sweeps)!=2 or set(sweeps[0]["candidates"])!=set(sweeps[1]["candidates"]):
        raise ValueError("Require two matching, bracketed sweeps")
    out=[]
    controls=("fp16","ref") if control=="fp16" else ("fp16","w8","ref")
    for name in sweeps[0]["candidates"]:
        rows=[s["candidates"][name] for s in sweeps]
        if any(r.get("status")!="ok" or r.get("kernel_exact") is not True
               or r.get("exact_full_panels")!=[True,True]
               or r.get("exact_oracle_panels")!=[True,True]
               or tuple(r.get("variant",()))!=tuple(rows[0]["variant"]) for r in rows):
            continue
        gains={c:[r.get("vs_"+c,{}) for r in rows] for c in controls}
        if any(not cmp.get("stable") or not math.isfinite(cmp.get("speedup",0)) or cmp.get("speedup",0)<=1.05
               for comps in gains.values() for cmp in comps):
            continue
        out.append(dict(candidate=name,variant=rows[0]["variant"],
                        min_speedup=min(cmp["speedup"] for cmp in gains[control]),
                        min_vs_fp16=min(cmp["speedup"] for cmp in gains["fp16"]),
                        min_vs_ref=min(cmp["speedup"] for cmp in gains["ref"])))
    return sorted(out,key=lambda r:r["min_speedup"],reverse=True)


def benchmark_case(torch,kind,m,mod,packed,scales,g,panels,repeats,update,*,layer):
    from isocline_infer.kernels.w8a8_triton import linear as w8linear,packed_swiglu
    from isocline_infer.kernels.w4a8_triton import linear as reflinear
    from isocline_infer.kernels.w4a8_g32_native import pack_weights,linear,load_extension
    from isocline_infer.models.swiglu_activation import swiglu_activation
    from torch.nn.functional import linear as fp16linear

    control=active_control(kind,m)
    qw,sw,inv=mod.w8a8_weight,mod.w8a8_scales,mod.w8a8_inverse
    n,k=qw.shape
    if g!=32 or GEOMETRY[kind]!=(k,n) or any(x.shape!=(m,k) for x in panels):
        raise ValueError("Unexpected G32 MLP geometry")
    ext=load_extension()
    native=pack_weights(packed,scales)
    rt=(16 if m<=16 else 32,64,32,4,2)
    bt=baseline_tile(kind,m,k,n)
    epilogue=packed_swiglu if kind=="gate_up" else lambda x:x

    def ref_raw(x):
        return reflinear(x,packed,scales,group_size=32,tile=rt,inverse_scale=inv)
    def reference(x):
        return epilogue(ref_raw(x))
    def fp16(x):
        if kind=="gate_up":
            return swiglu_activation(layer.gate_proj(x),layer.up_proj(x))
        return fp16linear(x,mod.weight)
    def w8(x):
        if bt is None:
            raise ValueError("W8 decode path inactive")
        return epilogue(w8linear(x,qw,sw,tile=bt,inverse_scale=inv))

    controls={"fp16":fp16,"ref":reference}
    if control=="w8":
        controls["w8"]=w8
    refs=[controls[control](x) for x in panels]
    exacts=[ref_raw(x) for x in panels]
    idx=torch.arange(min(n,512),device=qw.device)*n//min(n,512)
    sm=min(m,8)
    oracles=[packed_reference(torch,x[:sm].contiguous(),packed,scales,32,inv,idx) for x in panels]
    if not all(bitwise(torch,y[:sm].index_select(1,idx),r) for y,r in zip(exacts,oracles)):
        raise RuntimeError("G32 MLP reference arithmetic mismatch")
    names={f"{e}_w{w}_n{nt}_m{mt}":(e,w,nt,mt) for e,w,nt,mt in variants(m)}
    result=dict(kind=kind,M=m,K=k,N=n,group_size=32,active_control=control,
                active_weight_bytes=(qw.numel()+sw.numel()*4 if control=="w8" else n*k*2),
                packed_weight_bytes=native.numel()*native.element_size(),
                reference_tile=bt,g32_reference_tile=rt,epilogue="swiglu" if kind=="gate_up" else "none",
                extension=ext.__file__,sweeps=[],gpu_before=gpu_snapshot())
    for si,order in enumerate((list(names),list(reversed(names)))):
        x=panels[si]
        sweep=dict(candidates={})
        for c,fn in controls.items():
            sweep[c+"_before"]=event_timings(torch,lambda:fn(x),repeats,graph=True)
        for name in order:
            variant=names[name]
            row=dict(variant=variant,status="pending")
            def raw(p): return linear(p,native,variant=variant,inverse_scale=inv)
            def fn(p): return epilogue(raw(p))
            try:
                full,ind,errors=[],[],[]
                for p,e,w,o in zip(panels,exacts,refs,oracles):
                    got=raw(p)
                    full.append(bitwise(torch,got,e))
                    ind.append(bitwise(torch,got[:sm].index_select(1,idx),o))
                    errors.append(projection_error(torch,w,epilogue(got),kind))
                    del got
                row.update(kernel_exact=all(full) and all(ind),exact_full_panels=full,
                           exact_oracle_panels=ind,projection_error=errors)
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
        for c,fn in reversed(list(controls.items())):
            sweep[c+"_after"]=event_timings(torch,lambda:fn(x),repeats,graph=True)
        for row in sweep["candidates"].values():
            if row["status"]=="ok":
                for c in controls:
                    row["vs_"+c]=paired_summary(sweep[c+"_before"],sweep[c+"_after"],row["timing"])
        result["sweeps"].append(sweep)
        update(result)
    result["ranked"]=rank(result["sweeps"],control)
    result["gpu_after"]=gpu_snapshot()
    return result


if __name__=="__main__":
    main(benchmark=benchmark_case, default_cases=CASES, legal_cases=set(CASES),
         groups=(32,),with_layer=True,reference_label="active tuned W8A8 or FP16 decode, plus FP16 control",
         scope="real layer-12 MLP projection stages with SwiGLU; no serving TPS")
