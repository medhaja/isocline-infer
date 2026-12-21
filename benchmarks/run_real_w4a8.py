"""Real-activation W4A8 preflight; no serving changes.

Compare channelwise and groupwise symmetric INT4 weights against exact
tuned W8A8 on two real activation panels. Validate packed integer math
independently, report projection error, and bracket CUDA Graph timings.
"""
import argparse
import gc
import math
import os
from pathlib import Path
import subprocess
import sys

from benchmarks.benchmark_cross_engine import digest,save
from benchmarks.run_linux_fp16_comparison import ROOT,configure_linux_threading
from benchmarks.run_linux_fused_w8a8_ablation import runtime_probe
from benchmarks.run_linux_paired_decode_ablation import overrides,logit_gate,nll_gate,WIDTHS
from benchmarks.run_linux_idle_coalesce import qualified_proof
from benchmarks.run_linux_batch_numerics import select_trial
from benchmarks.run_sglang_comparison import baseline,load
from benchmarks.profile_linux_smooth_w8a8 import load_profile_model
from benchmarks.run_gpu_roofline import event_timings,gpu_snapshot
from benchmarks.run_paired_kv_gather import paired_summary
from benchmarks.run_w8a8_preflight import kernel_has_int8_mma
from benchmarks.run_real_w8a8_gemm import capture,panel,bitwise,LAYER
from isocline_infer.models.w8a8_policy import select_tile,select_tuned_tile

DEFAULT_CASES=("head:1","head:16","head:32","gate_up:32","gate_up:4096","down:4096")
LEGAL_CASES=set(DEFAULT_CASES)|{"gate_up:16","gate_up:128","gate_up:512","down:128","down:512"}
GROUPS=(0,64,128)


def parse_cases(values,legal_cases=LEGAL_CASES):
    if not values or len(set(values))!=len(values) or not set(values)<=legal_cases:
        raise ValueError("Require unique measured projection shapes")
    return [(v.split(":")[0],int(v.split(":")[1])) for v in values]


def tiles(m,g):
    if g not in GROUPS or m<1: raise ValueError("Invalid tile request")
    bm=16 if m<=16 else 32 if m<=32 else 64
    if g==0:
        return [(bm,64,64,4,3),(bm,64,128,4,2),(bm,128,128,4,2)]
    return [(bm,64,g,4,2),(bm,128,g,4,2),(bm,64,g,4,3)]


def baseline_tile(kind,m,k,n):
    return select_tuned_tile(kind,m,k,n,enabled=True,smoothed=True) or select_tile(kind,m)


def packed_reference(torch,x,packed,scales,group_size,inv,indices):
    """Independent FP32 exact integer-dot oracle over sampled output channels.

    TF32 is disabled by the caller. Max possible integer magnitude at
    K<=4864 is below 2**24, so FP32 dot is exact in this geometry.
    """
    from isocline_infer.kernels.w8a8_triton import quantize_activations
    from isocline_infer.kernels.w4a8_triton import unpack_weights
    a,sa=quantize_activations(x,inv)
    w=unpack_weights(packed.index_select(0,indices))
    s=scales.index_select(1,indices)
    k=a.shape[-1]
    if group_size==0:
        return ((a.float()@w.float().T)*sa[:,None]*s[0][None,:]).half()
    out=torch.zeros((a.shape[0],len(indices)),device=x.device,dtype=torch.float32)
    for i in range(k//group_size):
        lo=i*group_size
        hi=lo+group_size
        d=a[:,lo:hi].float()@w[:,lo:hi].float().T
        out=out+d*s[i][None,:]
    return (out*sa[:,None]).half()


def projection_error(torch,ref,got,kind):
    # At most 32 evenly spaced rows, all output columns. Scope is explicit.
    if ref.shape!=got.shape: raise ValueError("Projection output shape mismatch")
    m=ref.shape[0]
    ind=torch.arange(min(m,32),device=ref.device)*m//min(m,32)
    a=got.index_select(0,ind).float()
    b=ref.index_select(0,ind).float()
    if not bool((torch.isfinite(a).all()&torch.isfinite(b).all()).item()):
        raise ValueError("Nonfinite projection output")
    diff=a-b
    rel=float((diff.square().mean()/b.square().mean().clamp_min(1e-12)).sqrt().item())
    cos=torch.nn.functional.cosine_similarity(a,b,dim=-1)
    r=dict(sampled_rows=len(ind),columns=a.shape[-1],relative_rmse=rel,
           max_abs=float(diff.abs().max().item()),min_cosine=float(cos.min().item()))
    if kind=="head":
        r["top1_mismatches"]=int((a.argmax(-1)!=b.argmax(-1)).sum().item())
        at=a.topk(5,dim=-1).indices
        bt=b.topk(5,dim=-1).indices
        r["mean_top5_overlap"]=float((at[:,:,None]==bt[:,None,:]).any(-1).float().mean().item())
    return r


def rank(sweeps):
    if len(sweeps)!=2 or set(sweeps[0]["candidates"])!=set(sweeps[1]["candidates"]):
        raise ValueError("Require two matching candidate sweeps")
    result=[]
    for name in sweeps[0]["candidates"]:
        rows=[s["candidates"][name] for s in sweeps]
        if any(r.get("status")!="ok" or r.get("kernel_exact") is not True
                or r.get("int8_mma_ptx") is not True or not r.get("comparison",{}).get("stable") for r in rows):
            continue
        gains=[r["comparison"]["speedup"] for r in rows]
        if min(gains)>1.05:
            result.append(dict(candidate=name,tile=rows[0]["tile"],min_speedup=min(gains),speedups=gains))
    return sorted(result,key=lambda x:x["min_speedup"],reverse=True)


def benchmark_case(torch,kind,m,mod,packed,scales,g,panels,repeats,update):
    from isocline_infer.kernels.w8a8_triton import linear as w8linear
    from isocline_infer.kernels.w4a8_triton import linear
    qw,sw,inv=mod.w8a8_weight,mod.w8a8_scales,mod.w8a8_inverse
    n,k=qw.shape
    bt=baseline_tile(kind,m,k,n)
    if bt is None: raise ValueError("Reference W8A8 shape not active")
    def ref(x): return w8linear(x,qw,sw,tile=bt,inverse_scale=inv)
    refs=[ref(x) for x in panels]
    sample_n=min(n,512)
    idx=torch.arange(sample_n,device=qw.device)*n//sample_n
    sample_m=min(m,8)
    oracles=[packed_reference(torch,x[:sample_m].contiguous(),packed,scales,g,inv,idx) for x in panels]
    variants={"tile_"+"_".join(map(str,t)):t for t in tiles(m,g)}
    w8bytes=qw.numel()*qw.element_size()+sw.numel()*sw.element_size()
    w4bytes=packed.numel()*packed.element_size()+scales.numel()*scales.element_size()
    result=dict(kind=kind,M=m,K=k,N=n,group_size=g,reference_tile=bt,
                weight_bytes_w8=w8bytes,weight_bytes_w4=w4bytes,
                weight_compression=w8bytes/w4bytes,sweeps=[],gpu_before=gpu_snapshot())
    for order in (list(variants),list(reversed(variants))):
        x=panels[len(result["sweeps"])]
        sweep=dict(reference_before=event_timings(torch,lambda:ref(x),repeats,graph=True),
                   candidates={})
        for name in order:
            tile=variants[name]
            row=dict(tile=tile,status="pending")
            def fn(p,return_kernel=False):
                return linear(p,packed,scales,group_size=g,tile=tile,inverse_scale=inv,return_kernel=return_kernel)
            memory_before=torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            try:
                exact=[]
                errors=[]
                for p,r,oracle in zip(panels,refs,oracles):
                    got=fn(p)
                    sample=got[:sample_m].index_select(1,idx)
                    exact.append(bitwise(torch,sample,oracle))
                    errors.append(projection_error(torch,r,got,kind))
                    del got,sample
                row.update(kernel_exact=all(exact),exact_panels=exact,projection_error=errors,
                           oracle_rows=sample_m,oracle_columns=sample_n)
                got,h=fn(x,return_kernel=True)
                mma,_=kernel_has_int8_mma(h)
                row["int8_mma_ptx"]=mma
                del got,h
                if row["kernel_exact"] and mma:
                    row["timing"]=event_timings(torch,lambda:fn(x),repeats,graph=True,label=name)
                    row["status"]="ok"
                else:
                    row["status"]="math_failed"
            except Exception as exc:
                torch.cuda.synchronize()
                row.update(status="unavailable",error=repr(exc))
            row["peak_extra_allocated_mib"]=max(0,torch.cuda.max_memory_allocated()-memory_before)/2**20
            sweep["candidates"][name]=row
            print(kind,m,"group",g,name,row["status"],row.get("timing",{}).get("median_ms"),flush=True)
            gc.collect()
        sweep["reference_after"]=event_timings(torch,lambda:ref(x),repeats,graph=True)
        for row in sweep["candidates"].values():
            if row["status"]=="ok":
                row["comparison"]=paired_summary(sweep["reference_before"],sweep["reference_after"],row["timing"])
        result["sweeps"].append(sweep)
        update(result)
    result["ranked"]=rank(result["sweeps"])
    result["gpu_after"]=gpu_snapshot()
    return result


def main(*, benchmark=benchmark_case, default_cases=DEFAULT_CASES, scope=None, groups=GROUPS,
         legal_cases=LEGAL_CASES, with_layer=False, reference_label=None):
    p=argparse.ArgumentParser(description=scope or __doc__)
    p.add_argument("--model-path",type=Path,required=True)
    p.add_argument("--baseline-dir",type=Path,required=True)
    p.add_argument("--paired-proof",type=Path,required=True)
    p.add_argument("--tuned-proof",type=Path,required=True)
    p.add_argument("--output-dir",type=Path,required=True)
    p.add_argument("--cases",nargs="+",default=default_cases)
    p.add_argument("--groups",nargs="+",type=int,choices=groups,default=groups)
    p.add_argument("--repeats",type=int,default=15)
    a=p.parse_args()
    if (sys.platform!="linux" or a.output_dir.exists() or not 1<=a.repeats<=100
            or not a.groups or len(set(a.groups))!=len(a.groups)):
        p.error("Linux, fresh output, unique groups, 1-100 repeats required")
    cases=parse_cases(a.cases,legal_cases)
    configure_linux_threading()
    model_path=a.model_path.resolve(strict=True)
    manifest,prior,_=baseline(a.baseline_dir,model_path)
    proof=load(a.paired_proof/"summary.json")
    tuned=load(a.tuned_proof/"summary.json")
    if (not qualified_proof(proof,manifest,model_path) or not tuned.get("complete")
            or not tuned.get("qualified") or tuned["model"]!=str(model_path)
            or tuned["workload_sha256"]!=digest(manifest) or tuned["runtime"]!=proof["runtime"]
            or set(tuned.get("results",{}))!={str(b) for b in WIDTHS}
            or not all(logit_gate(r,"paired") for r in tuned["results"].values())
            or not nll_gate(tuned["nll"]["reference"],tuned["nll"]["tuned"],"paired")):
        p.error("Require exact tuned W8A8 qualification evidence")
    from run_isocline_infer_v2 import plan,clean_environment
    settings=plan("small-fp16",model_path=model_path)["environment"]
    settings.update(overrides("paired"))
    settings.update(ISOCLINE_INFER_BATCHED_GRAPH="0",ISOCLINE_INFER_PADDED_GRAPH="0",
                    ISOCLINE_INFER_W8A8_TUNED_GEMM="0",ISOCLINE_INFER_IDLE_COALESCE_MS="0")
    env=clean_environment(os.environ,settings)
    os.environ.clear()
    os.environ.update(env)
    import torch
    import triton
    from isocline_infer.models.tokenizer import Tokenizer
    from isocline_infer.models.weight_loader import load_model
    from isocline_infer.kernels.preload import preload_cuda_extensions
    from isocline_infer.kernels.w4a8_triton import quantize_weights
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
    meta=dict(schema=1,scope=scope or "isolated W4A8 GEMMs, real layer-12 and LM-head weights/activation panels; not model quality or serving TPS",
              model=str(model_path),runtime=runtime,triton=triton.__version__,
              commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
              workload_sha256=digest(manifest),prompt_sha256=[digest(p) for p in prompts],
              layer=LAYER,complete=False,reference=reference_label or "fastest qualified exact tuned W8A8 tiles when measured",
              group_modes=a.groups,groups_scale="FP32 per-channel (0) or per K group",
              gpu_before=gpu_snapshot(),results={})
    def persist(): save(a.output_dir/"summary.json",meta)
    persist()
    try:
        model=load_profile_model(torch,load_model,model_path)
        if model.w8a8_mode!="smooth_combined" or any(l.mlp.w8a8_gate_up.fused for l in model.model.layers):
            raise ValueError("Expected unfused smooth W8A8")
        cal=model.w8a8_calibration
        if any(cal[k]!=proof["calibration"][k] for k in ("calibration_sha256","alpha","projections","tokens")):
            raise ValueError("Calibration mismatch")
        meta["calibration"]=cal
        preload_cuda_extensions()
        layer=model.model.layers[LAYER].mlp
        modules=dict(head=model.lm_head,gate_up=layer.w8a8_gate_up,down=layer.down_proj)
        with torch.inference_mode():
            snaps=[capture(torch,model,p) for p in prompts]
            print("Captured two real activation panels",flush=True)
            for kind in dict.fromkeys(k for k,m in cases):
                mod=modules[kind]
                raw=(torch.cat((layer.gate_proj.weight,layer.up_proj.weight),dim=0) if kind=="gate_up"
                     else mod.weight)
                inv=mod.w8a8_inverse
                # Recover the calibrated positive scale from its stored reciprocal.
                input_scale=inv.reciprocal().contiguous()
                for g in a.groups:
                    packed,scales=quantize_weights(raw,group_size=g,input_scale=input_scale)
                    for _,m in (c for c in cases if c[0]==kind):
                        key=f"{kind}:{m}:g{g}"
                        def update(result):
                            meta["results"][key]=result
                            persist()
                        r=benchmark(torch,kind,m,mod,packed,scales,g,
                            [panel(s,kind,m) for s in snaps],a.repeats,update,
                            **({"layer":layer} if with_layer else {}))
                        update(r)
                        print("RANKED",key,r["ranked"],flush=True)
                    del packed,scales
                    gc.collect()
                    torch.cuda.empty_cache()
                del raw,input_scale
        meta["complete"]=True
    except Exception as exc:
        meta["error"]=repr(exc)
        raise
    finally:
        meta["gpu_after"]=gpu_snapshot()
        persist()


if __name__=="__main__":
    main()
