"""Native W8A8 real MLP projection sweep on SM86.

Compare actual active FP16/tuned W8 paths and explicit Triton W8 references.
All native variants must match the W8 integer arithmetic exactly on both
real activation panels. Include activation quantization and SwiGLU in timing.
"""
import argparse
import gc
import math
import os
from pathlib import Path
import subprocess
import sys

from benchmarks.benchmark_cross_engine import digest,save
from benchmarks.run_linux_batch_numerics import select_trial
from benchmarks.run_linux_fp16_comparison import ROOT,configure_linux_threading
from benchmarks.run_linux_fused_w8a8_ablation import runtime_probe
from benchmarks.run_linux_idle_coalesce import qualified_proof
from benchmarks.run_linux_paired_decode_ablation import overrides,logit_gate,nll_gate,WIDTHS
from benchmarks.run_sglang_comparison import baseline,load
from benchmarks.profile_linux_smooth_w8a8 import load_profile_model
from benchmarks.run_real_w8a8_gemm import capture,panel,bitwise,LAYER
from benchmarks.run_real_w4a8 import baseline_tile,projection_error
from benchmarks.run_gpu_roofline import event_timings,gpu_snapshot
from benchmarks.run_paired_kv_gather import paired_summary
from benchmarks.run_real_g32_mlp import active_control,GEOMETRY
from isocline_infer.kernels.w8a8_native_split import variants

CASES=tuple(f"{k}:{m}" for k in ("gate_up","down") for m in (1,4,16,32))


def reference_tiles(kind,m,k,n):
    active=baseline_tile(kind,m,k,n)
    base=active or (16 if m<=16 else 32,64,128,4,2)
    extra=(16 if m<=16 else 32,128,128,4,2)
    return (base,extra) if active is None and base!=extra else (base,)


def oracle(torch,a,sa,w,sw):
    # FP64 integer matmul is exact for all possible signed byte inputs here.
    # FP32 is not sufficient (K*128^2 can exceed 2**24).
    d=(a.double()@w.double().T).float()
    return (d*sa[:,None]*sw[None,:]).half()


def rank(sweeps,active):
    if active not in ("fp16","w8") or len(sweeps)!=2 or set(sweeps[0]["candidates"])!=set(sweeps[1]["candidates"]):
        raise ValueError("Need matching bracketed sweeps")
    out=[]
    for name in sweeps[0]["candidates"]:
        rows=[s["candidates"][name] for s in sweeps]
        if any(r.get("status")!="ok" or r.get("exact_panels")!=[True,True]
               or r.get("exact_oracle")!=[True,True] or tuple(r.get("variant",()))!=tuple(rows[0]["variant"]) for r in rows):
            continue
        controls=set(rows[0].get("comparisons",{}))
        required=({"w8"} if active=="w8" else {"fp16","w8","w8_extra"})
        if not required<=controls or any(set(r["comparisons"])!=controls for r in rows):
            continue
        gains={k:[r["comparisons"][k] for r in rows] for k in required}
        if any(not x.get("stable") or not math.isfinite(x.get("speedup",0)) or x.get("speedup",0)<=1.05
               for v in gains.values() for x in v):
            continue
        out.append(dict(candidate=name,variant=rows[0]["variant"],
            min_speedup=min(x["speedup"] for x in gains[active]),
            min_vs_w8=min(x["speedup"] for x in gains["w8"])))
    return sorted(out,key=lambda r:r["min_speedup"],reverse=True)


def benchmark(torch,kind,m,layer,panels,repeats,update):
    from isocline_infer.kernels.w8a8_native_split import pack_weights,linear,load_extension
    from isocline_infer.kernels.w8a8_triton import linear as triton_linear,packed_swiglu,quantize_activations
    from isocline_infer.models.swiglu_activation import swiglu_activation
    from torch.nn.functional import linear as fp16linear
    mod=layer.w8a8_gate_up if kind=="gate_up" else layer.down_proj
    qw,sw,inv=mod.w8a8_weight,mod.w8a8_scales,mod.w8a8_inverse
    n,k=qw.shape
    if (k,n)!=GEOMETRY[kind] or any(x.shape!=(m,k) for x in panels):
        raise ValueError("Unexpected real projection geometry")
    ext=load_extension()
    active=active_control(kind,m)
    tiles=reference_tiles(kind,m,k,n)
    packed=pack_weights(qw)
    epilogue=packed_swiglu if kind=="gate_up" else lambda x:x
    def fp16(x):
        return swiglu_activation(layer.gate_proj(x),layer.up_proj(x)) if kind=="gate_up" else fp16linear(x,mod.weight)
    def base(x):
        return triton_linear(x,qw,sw,tile=tiles[0],inverse_scale=inv)
    controls={"fp16":fp16,"w8":lambda x:epilogue(base(x))}
    if len(tiles)==2:
        controls["w8_extra"]=lambda x:epilogue(triton_linear(x,qw,sw,tile=tiles[1],inverse_scale=inv))
    refs=[base(x) for x in panels]
    idx=torch.arange(min(n,128),device=qw.device)*n//min(n,128)
    sm=min(m,8)
    expected=[]
    for x,r in zip(panels,refs):
        a,sa=quantize_activations(x[:sm].contiguous(),inv)
        o=oracle(torch,a,sa,qw.index_select(0,idx),sw.index_select(0,idx))
        if not bitwise(torch,r[:sm].index_select(1,idx),o):
            raise RuntimeError("Triton W8 reference failed independent oracle")
        expected.append(o)
    if len(tiles)==2 and not all(bitwise(torch,triton_linear(x,qw,sw,tile=tiles[1],inverse_scale=inv),r)
                                 for x,r in zip(panels,refs)):
        raise RuntimeError("Triton reference tiles disagree")
    errors=[projection_error(torch,fp16(x),epilogue(r),kind) for x,r in zip(panels,refs)]
    names={f"{e}_w{w}_m{mt}_s{s}":(e,w,mt,s) for e,w,mt,s in variants(m,k)}
    result=dict(kind=kind,M=m,K=k,N=n,active_control=active,reference_tiles=tiles,
                w8_vs_fp16_error=errors,packed_bytes=packed.numel()*packed.element_size(),
                extension=ext.__file__,sweeps=[],gpu_before=gpu_snapshot())
    for si,order in enumerate((list(names),list(reversed(names)))):
        x=panels[si]
        sweep={"candidates":{}}
        for c,fn in controls.items():
            sweep[c+"_before"]=event_timings(torch,lambda:fn(x),repeats,graph=True)
        for name in order:
            v=names[name]
            row=dict(status="pending",variant=v)
            def raw(p): return linear(p,packed,sw,variant=v,inverse_scale=inv)
            try:
                exact,ind=[],[]
                for p,r,o in zip(panels,refs,expected):
                    got=raw(p)
                    exact.append(bitwise(torch,got,r))
                    ind.append(bitwise(torch,got[:sm].index_select(1,idx),o))
                row.update(exact_panels=exact,exact_oracle=ind)
                if all(exact) and all(ind):
                    row["timing"]=event_timings(torch,lambda:epilogue(raw(x)),repeats,graph=True,label=name)
                    row["status"]="ok"
                else:
                    row["status"]="not_exact"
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
                row["comparisons"]={c:paired_summary(sweep[c+"_before"],sweep[c+"_after"],row["timing"])
                                    for c in controls}
        result["sweeps"].append(sweep)
        update(result)
    result["ranked"]=rank(result["sweeps"],active)
    result["gpu_after"]=gpu_snapshot()
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("model-path","baseline-dir","paired-proof","tuned-proof","output-dir"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--cases",nargs="+",choices=CASES,default=CASES)
    p.add_argument("--repeats",type=int,default=15)
    a=p.parse_args()
    if sys.platform!="linux" or a.output_dir.exists() or not 1<=a.repeats<=100 or len(a.cases)!=len(set(a.cases)):
        p.error("Linux, fresh output, distinct cases and 1-100 repeats required")
    configure_linux_threading()
    model_path=a.model_path.resolve(strict=True)
    manifest,prior,_=baseline(a.baseline_dir,model_path)
    proof=load(a.paired_proof/"summary.json")
    tuned=load(a.tuned_proof/"summary.json")
    if (not qualified_proof(proof,manifest,model_path) or not tuned.get("complete") or not tuned.get("qualified")
            or tuned["model"]!=str(model_path) or tuned["workload_sha256"]!=digest(manifest)
            or tuned["runtime"]!=proof["runtime"] or set(tuned["results"])!={str(b) for b in WIDTHS}
            or not all(logit_gate(r,"paired") for r in tuned["results"].values())
            or not nll_gate(tuned["nll"]["reference"],tuned["nll"]["tuned"],"paired")):
        p.error("Require matching qualified W8A8 proofs")
    commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    for q in (proof,tuned):
        subprocess.check_call(["git","merge-base","--is-ancestor",q["commit"],commit],cwd=ROOT)
    from run_isocline_infer_v2 import plan,clean_environment
    settings=plan("small-fp16",model_path=model_path)["environment"]
    settings.update(overrides("paired"),ISOCLINE_INFER_BATCHED_GRAPH="0",ISOCLINE_INFER_PADDED_GRAPH="0",
                    ISOCLINE_INFER_W8A8_TUNED_GEMM="0",ISOCLINE_INFER_IDLE_COALESCE_MS="0")
    env=clean_environment(os.environ,settings)
    os.environ.clear()
    os.environ.update(env)
    import torch
    import triton
    from isocline_infer.models.tokenizer import Tokenizer
    from isocline_infer.models.weight_loader import load_model
    from isocline_infer.kernels.preload import preload_cuda_extensions
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    runtime=runtime_probe()
    if runtime!=proof["runtime"] or any(runtime[k]!=prior[k] for k in runtime):
        raise ValueError("Runtime mismatch")
    tok=Tokenizer(model_path)
    prompts=[[list(tok.encode_chat(q["messages"])) for q in select_trial(manifest,r)["requests"]] for r in (1,2)]
    if digest(prompts[0])!=proof["prompt_ids_sha256"] or any(len(p)!=128 for group in prompts for p in group):
        raise ValueError("Prompt mismatch")
    a.output_dir.mkdir(parents=True)
    meta=dict(schema=1,scope="isolated native W8A8 MLP, real inputs; not model or HTTP throughput",
        model=str(model_path),runtime=runtime,triton=triton.__version__,commit=commit,
        workload_sha256=digest(manifest),prompt_sha256=[digest(p) for p in prompts],
        layer=LAYER,complete=False,results={},gpu_before=gpu_snapshot())
    def persist(): save(a.output_dir/"summary.json",meta)
    persist()
    try:
        model=load_profile_model(torch,load_model,model_path)
        if model.w8a8_mode!="smooth_combined" or any(l.mlp.w8a8_gate_up.fused for l in model.model.layers):
            raise ValueError("Expected smooth combined W8A8")
        meta["calibration"]=model.w8a8_calibration
        if any(meta["calibration"][k]!=proof["calibration"][k] for k in ("calibration_sha256","alpha","projections","tokens")):
            raise ValueError("Calibration mismatch")
        preload_cuda_extensions()
        with torch.inference_mode():
            snaps=[capture(torch,model,p) for p in prompts]
            layer=model.model.layers[LAYER].mlp
            for case in a.cases:
                kind,ms=case.split(":")
                m=int(ms)
                def update(r):
                    meta["results"][case]=r
                    persist()
                r=benchmark(torch,kind,m,layer,[panel(s,kind,m) for s in snaps],a.repeats,update)
                update(r)
                print("RANKED",case,r["ranked"],flush=True)
        meta["complete"]=True
    except Exception as e:
        meta["error"]=repr(e)
        raise
    finally:
        meta["gpu_after"]=gpu_snapshot()
        persist()


if __name__=="__main__":
    main()
