"""SM86 real-activation gate/up and down tuning after direct-GQA integration.

FP16 paired GEMM+SwiGLU and split-K down prototypes are compared to the
original cuBLAS + native SwiGLU. Smoothed W8A8 candidates use the same
reference inputs with calibrated weights. Independent device-graph times,
two real history steps, three representative layers and reversed sweeps.
No serving dispatch or cross-precision quality qualification.
"""
import argparse
import gc
import json
import math
import os
from pathlib import Path
import subprocess

from benchmarks.benchmark_cross_engine import save,digest
from benchmarks.run_linux_fp16_comparison import ROOT,configure_linux_threading
from benchmarks.run_linux_attention_quality import text_windows
from benchmarks.profile_linux_packed_mlp import capture_panel,LAYERS
from benchmarks.run_gpu_roofline import event_timings,gpu_snapshot
from benchmarks.run_linux_greedy_head import bracket,parse_cases


def metrics(torch,ref,out):
    if ref.shape!=out.shape or ref.dtype!=out.dtype or ref.dtype!=torch.float16:
        raise ValueError("Unexpected candidate output")
    if not bool(torch.isfinite(ref).all() and torch.isfinite(out).all()):
        raise RuntimeError("Nonfinite MLP output")
    a=ref.float().reshape(-1,ref.shape[-1])
    b=out.float().reshape_as(a)
    d=a-b
    relative=d.square().mean(-1).sqrt()/a.square().mean(-1).sqrt().clamp_min(1e-8)
    return dict(bitwise_exact=bool(torch.equal(ref.view(torch.int16),out.view(torch.int16))),
                max_abs_error=float(d.abs().max()),
                relative_rmse=float(d.square().mean().sqrt()/a.square().mean().sqrt().clamp_min(1e-8)),
                max_row_relative_rmse=float(relative.max()),
                min_cosine=float(torch.nn.functional.cosine_similarity(a,b,dim=-1).min()))


def rank_stage(layers,stage):
    """A speed-only quantized list is explicitly NOT a quality gate."""
    if not layers or any(len(layer[stage]["sweeps"])!=2 for layer in layers):
        return dict(fp16_exact=[],w8a8_speed_only=[])
    sweeps=[s for layer in layers for s in layer[stage]["sweeps"]]
    names=set(sweeps[0]["candidates"])
    if any(set(s["candidates"])!=names for s in sweeps):
        raise ValueError("Inconsistent tuning candidates")
    ranked=dict(fp16_exact=[],w8a8_speed_only=[])
    for name in sorted(names):
        runs=[s["candidates"][name] for s in sweeps]
        if not all(r.get("status")=="ok" and r.get("comparison",{}).get("stable") is True
                   and math.isfinite(r["comparison"]["speedup"])
                   and r["comparison"]["speedup"]>1.05 for r in runs):
            continue
        kind=runs[0]["precision"]
        local=[p for r in runs for p in r["panels"]]
        exact=all(p["stage"]["bitwise_exact"] and p["mlp"]["bitwise_exact"] for p in local)
        record=dict(name=name,minimum_speedup=min(r["comparison"]["speedup"] for r in runs),
                    max_speedup=max(r["comparison"]["speedup"] for r in runs),
                    stage_bitwise=all(p["stage"]["bitwise_exact"] for p in local),
                    mlp_bitwise=all(p["mlp"]["bitwise_exact"] for p in local),
                    max_mlp_relative_rmse=max(p["mlp"]["relative_rmse"] for p in local),
                    max_mlp_row_relative_rmse=max(p["mlp"]["max_row_relative_rmse"] for p in local),
                    min_mlp_cosine=min(p["mlp"]["min_cosine"] for p in local))
        if kind=="fp16" and exact:
            ranked["fp16_exact"].append(record)
        elif kind=="w8a8":
            ranked["w8a8_speed_only"].append(record)
    for rows in ranked.values():
        rows.sort(key=lambda r:r["minimum_speedup"],reverse=True)
    return ranked


def benchmark_stage(torch,mlp,stage,panels,refs,mlp_refs,candidates,repeats,persist,report,*,prime=False):
    if len(panels)!=2:
        raise ValueError("Expected two real activation panels")
    def reference(x):
        if stage=="gate":
            from isocline_infer.models.swiglu_activation import swiglu_activation
            return swiglu_activation(mlp.gate_proj(x),mlp.up_proj(x))
        return mlp.down_proj(x)
    if prime:
        # Compile candidates before the first reference bracket, then heat
        # the reference path. Actual trials still record all errors/metrics.
        report["prime_errors"]={}
        for name,(_,fn) in candidates.items():
            try:
                fn(panels[0])
                torch.cuda.synchronize()
            except Exception as exc:
                torch.cuda.synchronize()
                report["prime_errors"][name]=repr(exc)
        gc.collect();torch.cuda.empty_cache()
        event_timings(torch,lambda:reference(panels[0]),96,graph=True,label="mlp_prime_"+stage)
        persist()
    report["sweeps"]=[]
    for index,order in enumerate((list(candidates),list(reversed(candidates)))):
        x=panels[index]
        sweep=dict(panel=index,reference_before=event_timings(torch,lambda:reference(x),repeats,
                    graph=True,label="mlp_ref_"+stage),candidates={},gpu_before=gpu_snapshot())
        report["sweeps"].append(sweep)
        for name in order:
            precision,fn=candidates[name]
            r=dict(status="pending",precision=precision)
            sweep["candidates"][name]=r
            try:
                r["panels"]=[]
                for xq,ref,mlp_ref in zip(panels,refs,mlp_refs):
                    out=fn(xq)
                    # For gate candidates measure propagation through the
                    # original FP16 down projection; down uses reference gate.
                    full=mlp.down_proj(out) if stage=="gate" else out
                    r["panels"].append(dict(stage=metrics(torch,ref,out),mlp=metrics(torch,mlp_ref,full)))
                    del out,full
                base_alloc=torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
                r["timing"]=event_timings(torch,lambda:fn(x),repeats,graph=True,label=name)
                r["peak_extra_allocated_mib"]=max(0,torch.cuda.max_memory_allocated()-base_alloc)/2**20
                r["status"]="ok"
            except Exception as exc:
                # Candidate compilation/resource failures are recorded, not
                # silently replaced. Propagate any poisoned CUDA context.
                torch.cuda.synchronize()
                r.update(status="unavailable",error=repr(exc))
            print("MLP_CANDIDATE",stage,index,name,r["status"],r.get("timing",{}).get("median_ms"),
                  [(p["stage"]["bitwise_exact"],p["mlp"]["relative_rmse"]) for p in r.get("panels",[])],flush=True)
            persist()
            gc.collect();torch.cuda.empty_cache()
        sweep["reference_after"]=event_timings(torch,lambda:reference(x),repeats,
                                               graph=True,label="mlp_ref_after_"+stage)
        for r in sweep["candidates"].values():
            if r["status"]=="ok":
                r["comparison"]=bracket(sweep["reference_before"],sweep["reference_after"],r["timing"])
        sweep["gpu_after"]=gpu_snapshot()
        persist()


def layer_case(torch,mlp,panels,scales,index,repeats,report,persist):
    from isocline_infer.kernels.fused_fp16_mlp import fused_gate_up,splitk_down,GATE_TILES,DOWN_TILES
    from isocline_infer.kernels.w8a8_triton import linear,quantize_weights
    from isocline_infer.kernels.w8a8_fused_swiglu import fused_gate_up as int8_fused
    from isocline_infer.kernels.w8a8_intmm import intmm
    from isocline_infer.models.swiglu_activation import swiglu_activation
    w=mlp._packed_gate_up_weight
    dw=mlp.down_proj.weight
    gs,ds=(scales[f"{index}.{kind}"] for kind in ("gate_up","down"))
    gw,gsc=quantize_weights(w,input_scale=gs)
    qw,qsc=quantize_weights(dw,input_scale=ds)
    gi,di=gs.reciprocal().contiguous(),ds.reciprocal().contiguous()
    gate_refs=[swiglu_activation(mlp.gate_proj(x),mlp.up_proj(x)) for x in panels]
    down_refs=[mlp.down_proj(x) for x in gate_refs]
    ext=mlp._packed_gate_up_extension
    def activate(packed):
        shape=packed.shape
        return ext.forward(packed.reshape(-1,9728)).reshape(*shape[:-1],4864)

    gate={f"fp16_fused_{'_'.join(map(str,t))}":("fp16",lambda x,t=t:fused_gate_up(x,w,tile=t))
          for t in GATE_TILES}
    # Separate precision groups; packed cuBLAS is retained only as control
    # for this stage, since it did not qualify as a full-model optimization.
    gate["fp16_cublas_packed"]=("fp16",lambda x:activate(torch.nn.functional.linear(x,w)))
    gate["w8a8_fused_64_64"]=("w8a8",lambda x:int8_fused(x,gw,gsc,inverse_scale=gi,tile=(64,64,64,4,3)))
    gate["w8a8_fused_32_64"]=("w8a8",lambda x:int8_fused(x,gw,gsc,inverse_scale=gi,tile=(32,64,64,4,3)))
    gate["w8a8_fused_64_128"]=("w8a8",lambda x:int8_fused(x,gw,gsc,inverse_scale=gi,tile=(64,128,64,8,2)))
    gate["w8a8_intmm_packed"]=("w8a8",lambda x:activate(intmm(x,gw,gsc,inverse_scale=gi)))
    gate["w8a8_triton_packed"]=("w8a8",lambda x:activate(linear(x,gw,gsc,inverse_scale=gi,tile=(64,128,64,4,3))))
    down={f"fp16_splitk_{'_'.join(map(str,t))}":("fp16",lambda x,t=t:splitk_down(x,dw,tile=t))
          for t in DOWN_TILES}
    down["w8a8_intmm"]=("w8a8",lambda x:intmm(x,qw,qsc,inverse_scale=di))
    for tile in ((32,64,64,4,3),(64,128,64,4,3),(64,64,128,4,3),(32,128,128,4,2)):
        down[f"w8a8_triton_{'_'.join(map(str,tile))}"]=("w8a8",
                            lambda x,t=tile:linear(x,qw,qsc,inverse_scale=di,tile=t))
    report["gate"]={};report["down"]={}
    benchmark_stage(torch,mlp,"gate",panels,gate_refs,down_refs,gate,repeats,persist,report["gate"])
    benchmark_stage(torch,mlp,"down",gate_refs,down_refs,down_refs,down,repeats,persist,report["down"])


def main(*,layer_runner=layer_case,ranker=rank_stage,scope=__doc__):
    p=argparse.ArgumentParser(description=scope)
    p.add_argument("--model-path",type=Path,required=True)
    p.add_argument("--output-dir",type=Path,required=True)
    p.add_argument("--cases",nargs="+",default=["128:256","256:512"])
    p.add_argument("--sources",type=int,default=12)
    p.add_argument("--repeats",type=int,default=6)
    a=p.parse_args()
    cases=parse_cases(a.cases)
    if a.output_dir.exists() or not 2<=a.sources<=12 or not 2<=a.repeats<=20:
        p.error("Fresh output, 2..12 sources, 2..20 repeats required")
    configure_linux_threading()
    from run_isocline_infer_v2 import plan,clean_environment
    from benchmarks.run_linux_tuned_w8a8 import overrides
    from benchmarks.profile_linux_smooth_w8a8 import load_profile_model
    from benchmarks.run_linux_fused_w8a8_ablation import runtime_probe
    settings=plan("small-fp16",model_path=a.model_path)["environment"]
    settings.update(overrides("tuned"))
    settings.update(ISOCLINE_INFER_BATCHED_GRAPH="0",ISOCLINE_INFER_PADDED_GRAPH="0",
                    ISOCLINE_INFER_HIGH_CONCURRENCY_GRAPH="0",ISOCLINE_INFER_FUSED_GRAPH_METADATA="0",
                    ISOCLINE_INFER_PACKED_BATCH_METADATA="1",ISOCLINE_INFER_COMPACT_DECODE_METADATA="1",
                    ISOCLINE_INFER_VECTORIZED_DECODE="1",ISOCLINE_INFER_CHUNKED_DECODE="1",
                    ISOCLINE_INFER_COLD_PREFILL_GRAPH="0",ISOCLINE_INFER_W8A8_MODE="off",
                    ISOCLINE_INFER_W8A8_GRAPH_PLAN="",ISOCLINE_INFER_EXPERIMENTAL_DECODE="off",
                    ISOCLINE_INFER_ATTENTION_PRECISION="legacy",ISOCLINE_INFER_PACKED_QKV="0",
                    ISOCLINE_INFER_PROFILE="0",ISOCLINE_INFER_BLOCK_TABLE_GQA="1",
                    ISOCLINE_INFER_BLOCK_TABLE_GQA_GRAPH="0",ISOCLINE_INFER_FUSED_SWIGLU="1")
    env=clean_environment(os.environ,settings)
    os.environ.clear();os.environ.update(env)
    import torch
    from transformers import AutoTokenizer
    from isocline_infer.models.weight_loader import load_model
    from isocline_infer.kernels.preload import preload_cuda_extensions
    from isocline_infer.models.block_table_decode import eligible_model
    from isocline_infer.models.packed_mlp import prepare_packed_gate_up
    from isocline_infer.models.w8a8_smoothing import calibrate
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0)!=(8,6):
        raise RuntimeError("SM86 CUDA required")
    a.output_dir.mkdir(parents=True)
    q=dict(complete=False,scope=scope,runtime=runtime_probe(),model=str(a.model_path),
           commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
           sources=a.sources,repeats=a.repeats,environment=settings,cases=[])
    def persist():save(a.output_dir/"mlp.json",q)
    persist()
    model=load_profile_model(torch,load_model,a.model_path)
    preload_cuda_extensions()
    if not eligible_model(model,torch):
        raise RuntimeError("Expected unquantized FP16 Qwen2.5-0.5B")
    scales,calibration=calibrate(model,a.model_path,"smooth_mlp")
    q["calibration"]=calibration
    q["packed_layers"]=prepare_packed_gate_up(model);persist()
    tok=AutoTokenizer.from_pretrained(str(a.model_path),local_files_only=True)
    try:
        with torch.inference_mode():
            for b,c in cases:
                rows=text_windows(tok,c+1,a.sources)
                report=dict(batch=b,context=c,prompt_sha256=digest(rows),layers=[])
                q["cases"].append(report);persist()
                panels=[capture_panel(torch,model,rows,b,c,offset=o) for o in (8,7)]
                for index in LAYERS:
                    layer=dict(layer=index)
                    report["layers"].append(layer)
                    print("MLP_LAYER",b,c,index,flush=True)
                    layer_runner(torch,model.model.layers[index].mlp,[p[index] for p in panels],
                               scales,index,a.repeats,layer,persist)
                    gc.collect();torch.cuda.empty_cache()
                report["ranked_gate"]=ranker(report["layers"],"gate")
                report["ranked_down"]=ranker(report["layers"],"down")
                print("FUSED_MLP_CASE",b,c,json.dumps(dict(gate=report["ranked_gate"],down=report["ranked_down"])),flush=True)
                del panels;gc.collect();torch.cuda.empty_cache();persist()
            q["complete"]=True
    finally:
        persist()


if __name__=="__main__":
    main()
