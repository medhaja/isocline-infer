"""Profile real direct-GQA decode, and ablate the FP16 greedy vocabulary head.

Fixed reserved append slots are replayed without committing during device
timing. Two real text-derived hidden-state panels per shape. Compare cuBLAS
plus torch.argmax to fused projection/selection and cuBLAS plus tiled argmax.
Graph-event times are device-only, not executor/HTTP throughput.
"""
import argparse
import gc
import json
import math
import os
from pathlib import Path
import subprocess

from benchmarks.benchmark_cross_engine import digest, save
from benchmarks.run_linux_fp16_comparison import ROOT, configure_linux_threading
from benchmarks.run_linux_attention_quality import text_windows, seed_histories
from benchmarks.run_linux_scaling_preflight import pool_blocks, budget
from benchmarks.run_gpu_roofline import event_timings, gpu_snapshot

CASES=((64,256),(128,256),(256,256),(128,512),(256,512))


def parse_cases(values):
    out=tuple(tuple(map(int,v.split(":"))) for v in values)
    if not out or any(x not in CASES for x in out) or len(set(out))!=len(out):
        raise ValueError("Expected unique high-batch decode cases")
    return out


def bracket(before,after,candidate):
    a,b,c=(x["median_ms"] for x in (before,after,candidate))
    if not all(math.isfinite(x) and x>0 for x in (a,b,c)):
        raise ValueError("Invalid head timing")
    return dict(stable=max(a,b)/min(a,b)<=1.15,speedup=min(a,b)/c)


def rank(sweeps):
    if len(sweeps)!=2 or set(sweeps[0]["candidates"])!=set(sweeps[1]["candidates"]):
        return []
    winners=[]
    for name in sweeps[0]["candidates"]:
        rows=[s["candidates"][name] for s in sweeps]
        if all(r.get("status")=="ok" and r.get("qualified_numerics") is True
               and r.get("comparison",{}).get("stable") is True
               and r["comparison"]["speedup"]>1.05 for r in rows):
            winners.append(dict(name=name,min_speedup=min(r["comparison"]["speedup"] for r in rows)))
    return sorted(winners,key=lambda r:r["min_speedup"],reverse=True)


def winner_metrics(torch,logits,ids,scores):
    ref_scores,ref_ids=logits.max(dim=-1)
    if (ids.shape!=ref_ids.shape or scores.shape!=ref_scores.shape
            or ids.dtype!=torch.long or scores.dtype!=logits.dtype):
        raise ValueError("Invalid candidate output geometry")
    finite=bool(torch.isfinite(logits).all() and torch.isfinite(scores).all())
    if not finite:
        return dict(finite=False,exact_ids=False,exact_scores=False,max_score_error=None)
    mask=ids!=ref_ids
    mismatches=int(mask.sum())
    top=logits.topk(2,dim=-1).values.float()
    margins=(top[:,0]-top[:,1])[mask]
    if not bool(((ids>=0)&(ids<logits.shape[1])).all()):
        raise ValueError("Candidate ID out of vocabulary")
    regret=(ref_scores.float()-logits.gather(1,ids[:,None]).squeeze(1).float()).clamp_min(0)
    return dict(finite=True,rows=logits.shape[0],mismatches=mismatches,
                exact_ids=mismatches==0,exact_scores=bool(torch.equal(scores,ref_scores)),
                max_score_error=float((scores.float()-ref_scores.float()).abs().max()),
                max_reference_margin_on_mismatch=float(margins.max()) if mismatches else None,
                max_reference_regret=float(regret.max()))


def profile_panels(torch,model,rows,b,c,repeats,report,*,panel_count=2):
    if not 2<=panel_count<=8:
        raise ValueError("Expected 2..8 real decode panels")
    from isocline_infer.engine.batch import BatchItem
    from isocline_infer.engine.batch_executor import BatchedModelExecutor
    from benchmarks.run_linux_g32_mlp_model import release
    from isocline_infer.models.block_table_decode import FLAG
    os.environ[FLAG]="1"
    ex=None
    free,_=torch.cuda.mem_get_info()
    report["memory_budget"]=budget(b,c,free,graph=False)
    if not report["memory_budget"]["admitted"]:
        raise RuntimeError("Insufficient memory for real history fixture")
    try:
        ex=BatchedModelExecutor(model,num_blocks=pool_blocks(b,c),block_size=16)
        if not ex.block_table_decode or ex.decode_graphs is not None:
            raise RuntimeError("Expected block-table eager executor for fixed graph profiling")
        states=seed_histories(torch,ex,rows,b,c-8)
        panels=[]
        for i in range(panel_count):
            logical=c-8+i
            for state in states:
                ex.cache.reserve(state,1)
            items=[BatchItem(s,[rows[j%len(rows)][logical]],is_decode=True)
                   for j,s in enumerate(states)]
            batch=ex.build_batch(items)
            if batch.block_decode_metadata is None:
                raise RuntimeError("Expected direct block metadata")
            def backbone():
                h=model.model.forward_batch(batch,ex.cache)
                return h[0].index_select(0,batch.last_indices)
            hidden=backbone().contiguous().clone()
            if hidden.shape!=(b,896) or not bool(torch.isfinite(hidden).all()):
                raise RuntimeError("Unexpected Qwen activation panel")
            panels.append(hidden)
            if i==0:
                # Independent graphs, not additive timings. All use identical
                # fixed inputs and the same reserved physical append slots.
                funcs={"backbone_and_select":backbone,
                       "full_model_greedy":lambda:model.forward_batch(batch,ex.cache).argmax(-1)}
                for name,fn in funcs.items():
                    report[name]=event_timings(torch,fn,repeats,graph=True,label="head_profile_"+name)
                    gc.collect()
                    torch.cuda.empty_cache()
                # Warmups/replays touched only the current append position.
                if not torch.equal(hidden,backbone()):
                    raise RuntimeError("Fixed-history backbone did not reproduce")
            for state in states:
                ex.cache.commit(state,1)
        return panels
    finally:
        if ex is not None:
            release(ex,list(ex.cache.requests.values()))
            del ex
        gc.collect()
        torch.cuda.empty_cache()


def run_case(torch,model,panels,repeats,report,persist):
    from isocline_infer.kernels.fused_greedy_head import fused_greedy_head,tiled_argmax,TILES,ARGMAX_TILES
    w=model.lm_head.weight
    refs=[model.lm_head(x) for x in panels]
    if any(not bool(torch.isfinite(x).all()) for x in refs):
        raise RuntimeError("Nonfinite reference logits")
    report["logits_matrix_mib"]=refs[0].numel()*2/2**20
    report["head_weight_mib"]=w.numel()*2/2**20
    report["head_only"]=event_timings(torch,lambda:model.lm_head(panels[0]),repeats,
                                       graph=True,label="head_only")
    report["argmax_only"]=event_timings(torch,lambda:refs[0].argmax(-1),repeats,
                                         graph=True,label="argmax_only")
    report["sweeps"]=[]
    variants={f"fused_{'_'.join(map(str,t))}":("fused",t) for t in TILES}
    variants.update({f"cublas_argmax_{t}":("tiled",t) for t in ARGMAX_TILES})
    for i,order in enumerate((list(variants),list(reversed(variants)))):
        x=panels[i]
        ref_fn=lambda:model.lm_head(x).argmax(-1)
        sweep=dict(reference_before=event_timings(torch,ref_fn,repeats,graph=True,label="head_ref"),
                   candidates={},panel=i,gpu_before=gpu_snapshot())
        report["sweeps"].append(sweep)
        for name in order:
            kind,tile=variants[name]
            r=dict(kind=kind,tile=tile,status="pending")
            sweep["candidates"][name]=r
            if kind=="fused":
                def compute(a):
                    return fused_greedy_head(a,w,tile=tile)
            else:
                def compute(a):
                    return tiled_argmax(model.lm_head(a),tile=tile)
            try:
                # Both panels are tested independent of the timing order.
                r["panels"]=[winner_metrics(torch,ref,*compute(p))
                             for p,ref in zip(panels,refs)]
                r["qualified_numerics"]=all(
                    p["finite"] and p["exact_ids"] and (
                        p["max_score_error"]<=.03125 if kind=="fused" else p["exact_scores"])
                    for p in r["panels"])
                if kind=="fused":
                    _,_,compiled=fused_greedy_head(x,w,tile=tile,return_kernel=True)
                    ptx=compiled.asm.get("ptx","")
                    r["fp16_mma_ptx"]="mma.sync" in ptx and ".f16" in ptx
                    r["qualified_numerics"] &= r["fp16_mma_ptx"]
                    del compiled
                # Even mismatching candidates get a diagnostic time; ranking
                # requires exact IDs on both real panels.
                baseline_alloc=torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
                r["timing"]=event_timings(torch,lambda:compute(x)[0],repeats,graph=True,label=name)
                r["peak_extra_allocated_mib"]=max(0,torch.cuda.max_memory_allocated()-baseline_alloc)/2**20
                r["status"]="ok"
            except Exception as exc:
                # Compiler/resource failures are recorded, not promoted.
                # Synchronization errors are not swallowed.
                torch.cuda.synchronize()
                r.update(status="unavailable",error=repr(exc))
            print("GREEDY_HEAD",report["batch"],report["context"],i,name,
                  r["status"],r.get("qualified_numerics"),r.get("timing",{}).get("median_ms"),
                  flush=True)
            persist()
            gc.collect()
            torch.cuda.empty_cache()
        sweep["reference_after"]=event_timings(torch,ref_fn,repeats,graph=True,label="head_ref_after")
        for r in sweep["candidates"].values():
            if r["status"]=="ok":
                r["comparison"]=bracket(sweep["reference_before"],sweep["reference_after"],r["timing"])
        sweep["gpu_after"]=gpu_snapshot()
        persist()
    report["ranked"]=rank(report["sweeps"])


def main(*,scope=__doc__,prepare_runner=None,report_name="head.json",panel_count=2):
    p=argparse.ArgumentParser(description=scope)
    p.add_argument("--model-path",type=Path,required=True)
    p.add_argument("--output-dir",type=Path,required=True)
    p.add_argument("--cases",nargs="+",default=["64:256","128:256","256:512"])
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
                    ISOCLINE_INFER_BLOCK_TABLE_GQA_GRAPH="0")
    env=clean_environment(os.environ,settings)
    os.environ.clear();os.environ.update(env)
    import torch
    from transformers import AutoTokenizer
    from isocline_infer.models.weight_loader import load_model
    from isocline_infer.kernels.preload import preload_cuda_extensions
    from isocline_infer.models.block_table_decode import eligible_model
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0)!=(8,6):
        raise RuntimeError("SM86 CUDA required")
    a.output_dir.mkdir(parents=True)
    q=dict(complete=False,scope=scope,runtime=runtime_probe(),model=str(a.model_path),
           commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
           sources=a.sources,repeats=a.repeats,environment=settings,cases=[])
    def persist(): save(a.output_dir/report_name,q)
    persist()
    model=load_profile_model(torch,load_model,a.model_path)
    preload_cuda_extensions()
    if not eligible_model(model,torch):
        raise RuntimeError("Expected unquantized FP16 Qwen2.5-0.5B")
    runner=run_case
    if prepare_runner is not None:
        runner,metadata=prepare_runner(torch,model,a.model_path)
        q["prepared"]=metadata;persist()
    tok=AutoTokenizer.from_pretrained(str(a.model_path),local_files_only=True)
    q["panel_count"]=panel_count
    try:
        with torch.inference_mode():
            for b,c in cases:
                rows=text_windows(tok,c+1,a.sources)
                report=dict(batch=b,context=c,prompt_sha256=digest(rows),status="started")
                q["cases"].append(report);persist()
                panels=profile_panels(torch,model,rows,b,c,a.repeats,report,panel_count=panel_count)
                persist()
                runner(torch,model,panels,a.repeats,report,persist)
                report["status"]="ok"
                print("HEAD_CASE",b,c,json.dumps(dict(backbone_ms=report["backbone_and_select"]["median_ms"],
                    full_model_ms=report["full_model_greedy"]["median_ms"],
                    head_ms=report["head_only"]["median_ms"],argmax_ms=report["argmax_only"]["median_ms"],
                    ranked=report["ranked"])),flush=True)
                del panels;gc.collect();torch.cuda.empty_cache();persist()
            q["complete"]=True
    finally:
        persist()


if __name__=="__main__":
    main()
