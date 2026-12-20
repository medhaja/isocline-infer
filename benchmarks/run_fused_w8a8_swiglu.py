"""Measure paired W8A8 GEMM/SwiGLU fusion versus existing W8A8 path.

Tests shape-dependent tiles, both unscaled and smoothed activation inputs.
Uses actual first-layer checkpoint gate/up weights, synthetic activations.
Microbenchmark only, no serving throughput claim.
"""
import argparse
import json
import os
from pathlib import Path
import sys
from benchmarks.run_gpu_roofline import geometry,event_timings,gpu_snapshot
from benchmarks.run_w8a8_preflight import kernel_has_int8_mma
from isocline_infer.models.w8a8_policy import select_tile


def tiles(m):
    if m<=16:
        return [(16,64,64,4,2),(16,128,64,4,2)]
    if m<=64:
        return [(16,128,64,4,2),(32,64,64,4,3),(32,128,64,4,2)]
    return [(32,64,64,4,3),(32,128,64,4,3),(64,64,64,4,3)]


def run(model,g,out,repeats,batches):
    import torch
    import triton
    import torch.nn.functional as F
    from safetensors import safe_open
    from isocline_infer.kernels.w8a8_triton import linear,quantize_weights,packed_swiglu
    from isocline_infer.kernels.w8a8_fused_swiglu import fused_gate_up
    from isocline_infer.models.w8a8_smoothing import smooth_scale,column_max
    if torch.cuda.get_device_capability(0)!=(8,6):
        raise RuntimeError("SM86 CUDA required")
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32=False
    keys=["model.layers.0.mlp.gate_proj.weight","model.layers.0.mlp.up_proj.weight"]
    found={}
    for file in sorted(model.glob("model*.safetensors")):
        with safe_open(str(file),framework="pt",device="cpu") as sf:
            for key in keys:
                if key in sf.keys(): found[key]=sf.get_tensor(key)
    if set(found)!=set(keys):
        raise ValueError("Expected actual first-layer checkpoint weights")
    d,i=g["hidden"],g["intermediate"]
    w=torch.cat([found[k] for k in keys]).to(device="cuda",dtype=torch.float16)
    if w.shape!=(2*i,d):
        raise ValueError("Unexpected checkpoint projection shape")
    meta=dict(schema=1,scope="actual first-layer weights and synthetic activations, not serving",
              model=str(model),torch=str(torch.__version__),triton=triton.__version__,
              geometry=g,gpu=torch.cuda.get_device_name(0),complete=False,rows=[],gpu_before=gpu_snapshot())
    def save(): out.write_text(json.dumps(meta,indent=2,allow_nan=False)+"\n")
    save()
    try:
        with torch.inference_mode():
            for smooth in (False,True):
                cal=torch.randn(128,d,device="cuda",dtype=torch.float16)
                cal[:,::127]*=12
                s=smooth_scale(cal.float().abs().amax(0),column_max(w)) if smooth else None
                inv=None if s is None else s.reciprocal().contiguous()
                q,ws=quantize_weights(w,input_scale=s)
                for m in batches:
                    x=torch.randn(m,d,device="cuda",dtype=torch.float16)
                    x[:,::127]*=12
                    old_tile=select_tile("gate_up",m)
                    if old_tile is None: raise ValueError("Use measured gate/up row range")
                    old=lambda:packed_swiglu(linear(x,q,ws,tile=old_tile,inverse_scale=inv))
                    ref=old()
                    row=dict(M=m,smooth=smooth,reference_tile=list(old_tile),timings={},variants=[],
                             output_bytes_avoided=2*m*2*i*2)
                    for mode in ("eager","graph"):
                        row["timings"][mode]=event_timings(torch,old,repeats,
                            graph=mode=="graph",label=f"separate_M{m}_{smooth}_{mode}")
                    for tile in tiles(m):
                        y,h=fused_gate_up(x,q,ws,inverse_scale=inv,tile=tile,return_kernel=True)
                        mma,examples=kernel_has_int8_mma(h)
                        err=(y.float()-ref.float())
                        rmse=(err.square().mean()/ref.float().square().mean().clamp_min(1e-12)).sqrt().item()
                        exact=bool(torch.equal(y,ref))
                        if not mma or not bool(torch.isfinite(y).all().item()) or rmse>0.001:
                            raise RuntimeError(f"Fused math failed M={m} smooth={smooth} tile={tile} err={rmse}")
                        variant=dict(tile=list(tile),exact=exact,relative_rmse=rmse,
                                     max_abs=err.abs().max().item(),int8_mma_ptx=mma,ptx_examples=examples,timings={})
                        del y,h,err
                        for mode in ("eager","graph"):
                            fn=lambda:fused_gate_up(x,q,ws,inverse_scale=inv,tile=tile)
                            t=event_timings(torch,fn,repeats,graph=mode=="graph",
                                             label=f"fused_M{m}_{smooth}_{tile}_{mode}")
                            t["speedup"]=row["timings"][mode]["median_ms"]/t["median_ms"]
                            variant["timings"][mode]=t
                        row["variants"].append(variant)
                    meta["rows"].append(row)
                    print(json.dumps(row),flush=True)
                    save()
                    del ref,x,fn,old
                del q,ws,cal,s,inv
                torch.cuda.empty_cache()
        meta["complete"]=True
    except Exception as e:
        meta["error"]=repr(e)
        raise
    finally:
        meta["gpu_after"]=gpu_snapshot()
        save()
    print("\n=== BEST FUSED SPEEDUPS ===")
    for r in meta["rows"]:
        print(r["M"],r["smooth"],{mode:round(max(v["timings"][mode]["speedup"] for v in r["variants"]),3)
              for mode in ("eager","graph")},flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-path",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--batches",nargs="+",type=int,default=[8,16,32,64,128,256,512,1024,2048,4096])
    p.add_argument("--repeats",type=int,default=15)
    a=p.parse_args()
    if (sys.platform!="linux" or a.output.exists() or a.repeats<=0 or min(a.batches)<8
            or max(a.batches)>4096 or len(set(a.batches))!=len(a.batches)):
        p.error("Linux, fresh output and valid unique batches required")
    os.environ["MKL_THREADING_LAYER"]="GNU"
    os.environ.pop("MKL_SERVICE_FORCE_INTEL",None)
    g=geometry(json.loads((a.model_path/"config.json").read_text()))
    a.output.parent.mkdir(parents=True,exist_ok=True)
    run(a.model_path,g,a.output,a.repeats,a.batches)


if __name__=="__main__":
    main()
