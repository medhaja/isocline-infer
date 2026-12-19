"""Measure native Triton W8A8 against PyTorch FP16 on real projection geometry.

Synthetic microbenchmark, not an end-to-end or quality-equivalence claim.
Each quantized timing includes per-token activation quantization and fused
dequantization, excludes offline weight packing. No model serving changes.
"""
import argparse
import json
import os
from pathlib import Path
import sys

from benchmarks.run_gpu_roofline import geometry,event_timings,gpu_snapshot


def shapes(g):
    d,k,i,v=(g[n] for n in ("hidden","kv","intermediate","vocab"))
    return [("qkv",d,d+2*k,True),("gate_up",d,2*i,False),
            ("o_proj",d,d,False),("down_proj",i,d,False),("lm_head",d,v,False)]


def tiles(m):
    if m<=16:
        return [(16,64,64,4,2),(16,128,64,4,3)]
    if m<=32:
        return [(32,64,64,4,3),(16,128,64,4,3)]
    return [(32,64,64,4,3),(64,128,64,4,3)]


def kernel_has_int8_mma(handle):
    ptx=handle.asm.get("ptx","")
    lines=[line.strip() for line in ptx.splitlines()
           if "mma.sync" in line and ".s8" in line and ".s32" in line]
    return bool(lines),list(dict.fromkeys(lines))[:2]


def run(g,batches,repeats,modes,groups,output):
    import torch
    import triton
    import torch.nn.functional as F
    from isocline_infer.kernels.w8a8_triton import linear,quantize_weights,quantize_activations
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0)!=(8,6):
        raise RuntimeError("SM86 CUDA required")
    torch.manual_seed(321)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.set_num_threads(1)
    meta=dict(schema=1,scope="synthetic W8A8 projection preflight", complete=False,
              torch=str(torch.__version__),triton=triton.__version__,cuda=torch.version.cuda,
              gpu=torch.cuda.get_device_name(0),geometry=g,rows=[],gpu_before=gpu_snapshot())
    def save():
        output.write_text(json.dumps(meta,indent=2,allow_nan=False)+"\n")
    save()
    try:
        with torch.inference_mode():
            for name,k,n,has_bias in shapes(g):
                if name not in groups: continue
                w=torch.randn(n,k,device="cuda",dtype=torch.float16)*0.02
                bias=torch.randn(n,device="cuda",dtype=torch.float16)*0.01 if has_bias else None
                qw,sw=quantize_weights(w)
                for m in batches:
                    if name=="lm_head" and m>32: continue
                    x=torch.randn(m,k,device="cuda",dtype=torch.float16)
                    f=lambda:F.linear(x,w,bias)
                    # Check quantized math against an independent FP32
                    # integer-dot calculation over sampled output channels.
                    # Keep the complete output for finiteness checking.
                    sample_n=min(n,512)
                    qa,sa=quantize_activations(x)
                    sample_m=min(m,8)
                    ref=qa[:sample_m].float() @ qw[:sample_n].float().T
                    ref=ref*sa[:sample_m,None]*sw[None,:sample_n]
                    if bias is not None: ref+=bias[:sample_n].float()
                    ref=ref.half()
                    dense=f()[:sample_m,:sample_n].float().contiguous()
                    row=dict(group=name,M=m,K=k,N=n,flops=2*m*k*n,fp16={},variants=[])
                    for mode in modes:
                        row["fp16"][mode]=event_timings(torch,f,repeats,
                            graph=mode=="graph",label=f"{name}_M{m}_fp16_{mode}")
                    for t in tiles(m):
                        result,handle=linear(x,qw,sw,bias,tile=t,return_kernel=True)
                        mma,instructions=kernel_has_int8_mma(handle)
                        value=result[:sample_m,:sample_n].float()
                        err=value-ref.float()
                        quant_rmse=(err.square().mean()/ref.float().square().mean().clamp_min(1e-12)).sqrt().item()
                        dense_rmse=((value-dense).square().mean()/dense.square().mean().clamp_min(1e-12)).sqrt().item()
                        finite=bool(torch.isfinite(result).all().item())
                        if not finite or quant_rmse>0.001 or not mma:
                            raise RuntimeError(f"Invalid W8A8 kernel {name} {m} {t}: finite={finite}, relative_rmse={quant_rmse}, mma={mma}")
                        variant=dict(tile=list(t),int8_mma_ptx=mma,ptx_examples=instructions,
                                     quantized_math_relative_rmse=quant_rmse,
                                     fp16_relative_rmse=dense_rmse,finite=finite,timings={})
                        del result,value,err,handle
                        for mode in modes:
                            fn=lambda:linear(x,qw,sw,bias,tile=t)
                            timing=event_timings(torch,fn,repeats,graph=mode=="graph",
                                                label=f"{name}_M{m}_w8a8_{t}_{mode}")
                            timing["speedup_vs_fp16"]=row["fp16"][mode]["median_ms"]/timing["median_ms"]
                            timing["effective_TOPS"]=row["flops"]/(timing["median_ms"]*1e9)
                            variant["timings"][mode]=timing
                        row["variants"].append(variant)
                    row["best"]={mode:max(row["variants"],key=lambda v:v["timings"][mode]["speedup_vs_fp16"])["tile"] for mode in modes}
                    meta["rows"].append(row)
                    print(json.dumps(row),flush=True)
                    del x,qa,sa,ref,dense
                    # Remove the last closure's references before the next shape.
                    del f,fn
                    save()
                del w,bias,qw,sw
                torch.cuda.empty_cache()
        meta["complete"]=True
    except Exception as exc:
        meta["error"]=repr(exc)
        raise
    finally:
        meta["gpu_after"]=gpu_snapshot()
        save()
    for row in meta["rows"]:
        print(row["group"],row["M"],
              {mode:round(max(v["timings"][mode]["speedup_vs_fp16"] for v in row["variants"]),3)
               for mode in modes},flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-path",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--batches",nargs="+",type=int,default=[1,8,32,128,512,1024,4096])
    p.add_argument("--repeats",type=int,default=15)
    p.add_argument("--modes",nargs="+",choices=("eager","graph"),default=["graph"])
    p.add_argument("--groups",nargs="+",choices=("qkv","gate_up","o_proj","down_proj","lm_head"),
                   default=["qkv","gate_up","o_proj","down_proj","lm_head"])
    a=p.parse_args()
    if (sys.platform!="linux" or a.output.exists() or min(a.batches)<=0 or max(a.batches)>4096
            or len(set(a.batches))!=len(a.batches) or a.repeats<=0 or len(set(a.groups))!=len(a.groups)
            or len(set(a.modes))!=len(a.modes)):
        p.error("Linux only; unique valid batches/groups/modes and fresh output required")
    os.environ["MKL_THREADING_LAYER"]="GNU"
    os.environ.pop("MKL_SERVICE_FORCE_INTEL",None)
    g=geometry(json.loads((a.model_path/"config.json").read_text()))
    a.output.parent.mkdir(parents=True,exist_ok=True)
    run(g,a.batches,a.repeats,a.modes,a.groups,a.output)


if __name__=="__main__":
    main()
