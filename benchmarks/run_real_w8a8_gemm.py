"""Exact W8A8 GEMM tuning on real Qwen weights and activations.

Capture two original workload waves from the calibrated model, then compare
existing Triton tiles, expanded tiles and optional torch._int_mm + scaling.
No serving changes. All times include activation quantization and FP16
epilogue, and each candidate must be bitwise equal on both activation panels.
"""
import argparse
import gc
import os
from pathlib import Path
import subprocess
import sys

from benchmarks.benchmark_cross_engine import digest,save
from benchmarks.run_linux_fp16_comparison import ROOT,configure_linux_threading
from benchmarks.run_linux_fused_w8a8_ablation import runtime_probe
from benchmarks.run_linux_paired_decode_ablation import overrides
from benchmarks.run_linux_idle_coalesce import qualified_proof
from benchmarks.run_linux_batch_numerics import select_trial
from benchmarks.run_sglang_comparison import baseline,load
from benchmarks.profile_linux_smooth_w8a8 import load_profile_model
from benchmarks.run_gpu_roofline import event_timings,gpu_snapshot
from benchmarks.run_paired_kv_gather import paired_summary
from isocline_infer.models.w8a8_policy import select_tile

DEFAULT_CASES=("head:1","head:16","head:32","gate_up:16","gate_up:32",
               "gate_up:128","gate_up:512","gate_up:4096",
               "down:128","down:512","down:4096")
LAYER=12


def parse_cases(values):
    allowed=set(DEFAULT_CASES)
    if not values or len(set(values))!=len(values) or not set(values)<=allowed:
        raise ValueError("Require unique supported projection geometries")
    return [(v.rsplit(":",1)[0],int(v.rsplit(":",1)[1])) for v in values]


def tiles(kind,m):
    base=select_tile(kind,m)
    if base is None:
        raise ValueError("Cannot tune currently inactive quantized shape")
    if m<=16:
        variants=[(16,128,64,4,3),(16,64,128,4,2),(16,128,128,4,2),
                  (16,32,128,4,2),(16,128,64,8,2)]
    elif m<=32:
        variants=[(32,128,64,4,3),(32,64,128,4,2),(32,128,128,4,2),
                  (16,128,128,4,2),(32,128,64,8,2),(32,64,64,4,3)]
    else:
        variants=[(64,64,64,4,3),(64,128,128,4,2),(64,64,128,4,3),
                  (32,128,128,4,3),(64,128,64,8,3),(32,128,64,4,3)]
    return list(dict.fromkeys([base,*variants]))


def candidate_name(tile):
    return "triton_"+"_".join(map(str,tile))


def rank(sweeps):
    """Require bitwise equality plus >5% gain and stable bracket in both sweeps."""
    if len(sweeps)!=2:
        raise ValueError("Require two bracketed sweeps")
    if set(sweeps[0]["candidates"])!=set(sweeps[1]["candidates"]):
        raise ValueError("Candidate set mismatch")
    results=[]
    for name in sweeps[0]["candidates"]:
        a,b=[r["candidates"][name] for r in sweeps]
        if any(r.get("status")!="ok" or r.get("bitwise_exact") is not True
               or not r.get("comparison",{}).get("stable") for r in (a,b)):
            continue
        gains=[r["comparison"]["speedup"] for r in (a,b)]
        if min(gains)>1.05:
            results.append(dict(candidate=name,min_speedup=min(gains),speedups=gains,
                                tile=a.get("tile")))
    return sorted(results,key=lambda r:r["min_speedup"],reverse=True)


def capture(torch,model,prompts):
    from isocline_infer.engine.batch import BatchItem
    from isocline_infer.engine.batch_executor import BatchedModelExecutor
    ex=BatchedModelExecutor(model,num_blocks=1024,block_size=16)
    if ex.decode_graphs is not None: raise RuntimeError("Need eager activation capture")
    layer=model.model.layers[LAYER].mlp
    modules={"head":model.lm_head,"gate_up":layer.w8a8_gate_up,"down":layer.down_proj}
    snapshots={}
    handles=[]
    states=[]
    phase="prefill"
    def hook(name,x):
        key=(phase,name)
        if key in snapshots: raise RuntimeError(f"Duplicate activation {key}")
        snapshots[key]=x.reshape(-1,x.shape[-1]).detach().contiguous().clone()
    try:
        for name,mod in modules.items():
            handles.append(mod.register_forward_pre_hook(lambda mod,args,n=name:hook(n,args[0])))
        for i in range(32): states.append(ex.create_request(f"gemm-{i}"))
        ids=ex.execute_batch([BatchItem(s,p) for s,p in zip(states,prompts)],greedy=True)
        phase="decode"
        ex.execute_batch([BatchItem(s,[int(t)]) for s,t in zip(states,ids.tolist())],greedy=True)
        for ph in ("prefill","decode"):
            for name,k in (("head",896),("gate_up",896),("down",4864)):
                expected_m=32 if ph=="decode" or name=="head" else 4096
                if snapshots[(ph,name)].shape!=(expected_m,k):
                    raise RuntimeError(f"Unexpected {ph} {name} shape {snapshots[(ph,name)].shape}")
        return snapshots
    finally:
        for h in handles: h.remove()
        if not ex.failed:
            for s in states:
                if not s.closed: ex.release_request(s)
            ex.clear_prefix_cache()
            ex.cache.allocator.check_invariants()
            if ex.cache.allocator.num_free!=ex.cache.num_blocks:
                raise RuntimeError("Leaked KV pages")
        del ex
        gc.collect()
        torch.cuda.empty_cache()


def panel(snapshots,kind,m):
    phase="decode" if m<=32 else "prefill"
    x=snapshots[(phase,kind)]
    if x.shape[0]<m: raise ValueError("Insufficient actual activation rows")
    return x[:m].contiguous()


def bitwise(torch,a,b):
    return (a.dtype==b.dtype==torch.float16 and a.shape==b.shape
            and bool(torch.isfinite(a).all().item()) and bool(torch.isfinite(b).all().item())
            and bool(torch.equal(a.view(torch.int16),b.view(torch.int16))))


def benchmark_case(torch,mod,kind,m,panels,repeats,save_progress):
    from isocline_infer.kernels.w8a8_triton import linear
    from isocline_infer.kernels.w8a8_intmm import intmm
    from benchmarks.run_w8a8_preflight import kernel_has_int8_mma
    weight,scales,inv=mod.w8a8_weight,mod.w8a8_scales,mod.w8a8_inverse
    ref_tile=select_tile(kind,m)
    def ref(x):
        return linear(x,weight,scales,tile=ref_tile,inverse_scale=inv)
    refs=[ref(x) for x in panels]
    if not all(bool(torch.isfinite(y).all().item()) for y in refs):
        raise RuntimeError("Nonfinite reference output")
    variants={candidate_name(tile):tile for tile in tiles(kind,m) if tile!=ref_tile}
    if m>=32 and m%8==0: variants["torch_intmm"]=None
    result=dict(kind=kind,M=m,K=weight.shape[1],N=weight.shape[0],
                reference_tile=ref_tile,sweeps=[],gpu_before=gpu_snapshot())
    for order in (list(variants),list(reversed(variants))):
        x=panels[len(result["sweeps"])]
        sweep=dict(reference_before=event_timings(torch,lambda:ref(x),repeats,graph=True),
                   candidates={})
        for name in order:
            tile=variants[name]
            row=dict(tile=tile,status="pending")
            if tile is None:
                fn=lambda a:intmm(a,weight,scales,inverse_scale=inv)
            else:
                fn=lambda a:linear(a,weight,scales,tile=tile,inverse_scale=inv)
            try:
                memory_before=torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
                matches=[]
                for p,r in zip(panels,refs):
                    got=fn(p)
                    matches.append(bitwise(torch,got,r))
                    del got
                row["bitwise_exact"]=all(matches)
                row["exact_panels"]=matches
                if tile is not None:
                    got,handle=linear(x,weight,scales,tile=tile,inverse_scale=inv,return_kernel=True)
                    mma,_=kernel_has_int8_mma(handle)
                    row["int8_mma_ptx"]=mma
                    del got,handle
                    if not mma: raise RuntimeError("Missing signed INT8 Tensor Core instructions")
                if row["bitwise_exact"]:
                    row["timing"]=event_timings(torch,lambda:fn(x),repeats,graph=True,label=name)
                    row["status"]="ok"
                else:
                    row["status"]="not_exact"
            except Exception as exc:
                # Unsupported compiler/resource/backend paths are evidence,
                # not silent runtime fallback. A poisoned CUDA context must fail.
                torch.cuda.synchronize()
                row.update(status="unavailable",error=repr(exc))
            row["peak_extra_allocated_mib"]=max(0,torch.cuda.max_memory_allocated()-memory_before)/2**20
            sweep["candidates"][name]=row
            print(kind,m,name,row["status"],row.get("timing",{}).get("median_ms"),flush=True)
            del fn
            gc.collect()
        sweep["reference_after"]=event_timings(torch,lambda:ref(x),repeats,graph=True)
        for row in sweep["candidates"].values():
            if row["status"]=="ok":
                row["comparison"]=paired_summary(sweep["reference_before"],sweep["reference_after"],row["timing"])
        result["sweeps"].append(sweep)
        save_progress(result)
    result["ranked"]=rank(result["sweeps"])
    result["gpu_after"]=gpu_snapshot()
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-path",type=Path,required=True)
    p.add_argument("--baseline-dir",type=Path,required=True)
    p.add_argument("--paired-proof",type=Path,required=True)
    p.add_argument("--output-dir",type=Path,required=True)
    p.add_argument("--cases",nargs="+",default=DEFAULT_CASES)
    p.add_argument("--repeats",type=int,default=15)
    a=p.parse_args()
    if sys.platform!="linux" or a.output_dir.exists() or not 1<=a.repeats<=100:
        p.error("Linux, fresh output, 1-100 repeats required")
    cases=parse_cases(a.cases)
    configure_linux_threading()
    model_path=a.model_path.resolve(strict=True)
    manifest,prior,_=baseline(a.baseline_dir,model_path)
    proof=load(a.paired_proof/"summary.json")
    if not qualified_proof(proof,manifest,model_path): p.error("Require paired quality proof")
    from run_isocline_infer_v2 import plan,clean_environment
    settings=plan("small-fp16",model_path=model_path)["environment"]
    settings.update(overrides("paired"))
    settings.update(ISOCLINE_INFER_BATCHED_GRAPH="0",ISOCLINE_INFER_PADDED_GRAPH="0",
                    ISOCLINE_INFER_IDLE_COALESCE_MS="0")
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
    meta=dict(schema=1,scope="real layer-12 MLP and LM head activations; isolated GEMMs, not serving TPS",
              complete=False,model=str(model_path),runtime=runtime,triton=triton.__version__,
              commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
              workload_sha256=digest(manifest),prompt_sha256=[digest(p) for p in prompts],
              layer=LAYER,gpu_before=gpu_snapshot(),results={})
    def persist():
        save(a.output_dir/"summary.json",meta)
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
            print("Captured two real prefill and decode panels",flush=True)
            for kind,m in cases:
                key=f"{kind}:{m}"
                def update(r):
                    meta["results"][key]=r
                    persist()
                result=benchmark_case(torch,modules[kind],kind,m,
                                      [panel(s,kind,m) for s in snaps],a.repeats,update)
                update(result)
                print("RANKED",key,result["ranked"],flush=True)
        meta["complete"]=True
    except Exception as exc:
        meta["error"]=repr(exc)
        raise
    finally:
        meta["gpu_after"]=gpu_snapshot()
        persist()


if __name__=="__main__":
    main()
