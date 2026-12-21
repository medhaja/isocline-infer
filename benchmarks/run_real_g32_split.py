"""Native G32 Split-K down projection preflight, real layer-12 activations.

Require bitwise parity against an independent partition-order oracle and
bound floating-point reassociation versus the validated sequential path.
Compare actual FP16 and original native G32, two bracketed sweeps.
"""
import gc
import math

from benchmarks.run_real_w4a8 import main,projection_error
from benchmarks.run_real_w8a8_gemm import bitwise
from benchmarks.run_gpu_roofline import event_timings,gpu_snapshot
from benchmarks.run_paired_kv_gather import paired_summary
from isocline_infer.kernels.w4a8_g32_split import variants

WIDTHS=(1,4,16,32)
CASES=tuple(f"down:{m}" for m in WIDTHS)
SEQ={1:("vector",4,1,1),4:("mma",4,1,1),
     16:("mma",4,1,1),32:("mma",4,1,1)}


def bounds(groups,splits):
    if not 1<=splits<=groups:
        raise ValueError("Invalid split geometry")
    return [(groups*s//splits,groups*(s+1)//splits) for s in range(splits)]


def group_products(torch,x,packed,scales,inverse):
    """Each INT8/INT4 dot is exact in FP32 (32 terms), then one scale."""
    from isocline_infer.kernels.w8a8_triton import quantize_activations
    from isocline_infer.kernels.w4a8_triton import unpack_weights
    a,sa=quantize_activations(x,inverse)
    w=unpack_weights(packed)
    groups=a.shape[-1]//32
    return [(a[:,g*32:(g+1)*32].float()@w[:,g*32:(g+1)*32].float().T)*scales[g]
            for g in range(groups)],sa


def split_oracle(torch,products,sa,splits):
    acc=torch.zeros_like(products[0])
    for lo,hi in bounds(len(products),splits):
        part=torch.zeros_like(acc)
        for g in range(lo,hi):
            part=part+products[g]
        acc=acc+part
    return (acc*sa[:,None]).half()


def reassociation(torch,seq,got):
    f=seq.float()
    e=got.float()-f
    rmse=float((e.square().mean()/f.square().mean().clamp_min(1e-12)).sqrt().item())
    maximum=float(e.abs().max().item())
    peak=float(f.abs().max().item())
    return dict(relative_rmse=rmse,max_abs=maximum,reference_peak=peak,
                passed=math.isfinite(rmse) and math.isfinite(maximum)
                       and rmse<=1e-4 and maximum<=.001*peak+1e-6)


def rank(sweeps):
    if len(sweeps)!=2 or set(sweeps[0]["candidates"])!=set(sweeps[1]["candidates"]):
        raise ValueError("Require two matching sweeps")
    out=[]
    for name in sweeps[0]["candidates"]:
        rows=[s["candidates"][name] for s in sweeps]
        if any(r.get("status")!="ok" or r.get("exact_partition_oracle")!=[True,True]
               or r.get("reassociation_passed") is not True
               or tuple(r.get("variant",()))!=tuple(rows[0]["variant"]) for r in rows):
            continue
        comps={c:[r.get("vs_"+c,{}) for r in rows] for c in ("fp16","seq")}
        if any(not x.get("stable") or not math.isfinite(x.get("speedup",0)) or x.get("speedup",0)<=1.05
               for v in comps.values() for x in v):
            continue
        out.append(dict(candidate=name,variant=rows[0]["variant"],
                        min_speedup=min(x["speedup"] for x in comps["fp16"]),
                        min_vs_seq=min(x["speedup"] for x in comps["seq"])))
    return sorted(out,key=lambda r:r["min_speedup"],reverse=True)


def benchmark_case(torch,kind,m,mod,packed,scales,g,panels,repeats,update,*,layer):
    from isocline_infer.kernels.w4a8_g32_split import pack_weights,linear,load_extension
    from isocline_infer.kernels.w4a8_g32_native import linear as seqlinear
    from torch.nn.functional import linear as fp16linear

    if kind!="down" or m not in WIDTHS or g!=32 or mod.weight.shape!=(896,4864):
        raise ValueError("Unexpected G32 Split-K down geometry")
    inv=mod.w8a8_inverse
    n,k=mod.weight.shape
    ext=load_extension()
    native=pack_weights(packed,scales)
    def fp16(x): return fp16linear(x,mod.weight)
    def seq(x): return seqlinear(x,native,variant=SEQ[m],inverse_scale=inv)
    controls={"fp16":fp16,"seq":seq}
    fp=[fp16(x) for x in panels]
    sequential=[seq(x) for x in panels]
    expected=[]
    for x,y in zip(panels,sequential):
        products,sa=group_products(torch,x,packed,scales,inv)
        if not bitwise(torch,y,split_oracle(torch,products,sa,1)):
            raise RuntimeError("Sequential native G32 differs from independent oracle")
        expected.append({s:split_oracle(torch,products,sa,s) for s in (2,4,8,16)})
        del products,sa
    names={f"{e}_w{w}_m{mt}_s{s}":(e,w,mt,s) for e,w,mt,s in variants(m,k)}
    result=dict(kind=kind,M=m,K=k,N=n,group_size=32,active_control="fp16",
                sequential_variant=SEQ[m],extension=ext.__file__,sweeps=[],
                gpu_before=gpu_snapshot())
    for si,order in enumerate((list(names),list(reversed(names)))):
        sweep=dict(candidates={})
        x=panels[si]
        for c,fn in controls.items():
            sweep[c+"_before"]=event_timings(torch,lambda:fn(x),repeats,graph=True)
        for name in order:
            variant=names[name]
            s=variant[-1]
            row=dict(variant=variant,status="pending",workspace_bytes=s*m*n*4)
            def fn(p): return linear(p,native,variant=variant,inverse_scale=inv)
            try:
                exact,errors,delta=[],[],[]
                for i,p in enumerate(panels):
                    y=fn(p)
                    exact.append(bitwise(torch,y,expected[i][s]))
                    delta.append(reassociation(torch,sequential[i],y))
                    errors.append(projection_error(torch,fp[i],y,kind))
                    del y
                row.update(exact_partition_oracle=exact,reassociation=delta,
                           reassociation_passed=all(d["passed"] for d in delta),
                           projection_error=errors)
                if all(exact) and row["reassociation_passed"]:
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
    result["ranked"]=rank(result["sweeps"])
    result["gpu_after"]=gpu_snapshot()
    return result


if __name__=="__main__":
    main(benchmark=benchmark_case,default_cases=CASES,legal_cases=set(CASES),
         groups=(32,),with_layer=True,reference_label="active FP16 decode and original sequential G32",
         scope="G32 native Split-K down projection; real layer-12 panels; no serving TPS")
