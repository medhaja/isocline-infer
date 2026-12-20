"""Diagnose direct GQA rounding on reference-model real Q/K/V.

Replay fixed teacher histories with only a diagnostic eager hook, preserving
the production vectorized padded attention reference and actual cache. Read
captured Q and still-live historical KV slots after the wave. Compare scores,
probabilities and value outputs separately, then benchmark 24 distinct real
layers across the three hybrid combinations. No serving change.
"""
import argparse
import gc
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

from benchmarks.benchmark_cross_engine import digest,save
from benchmarks.run_linux_batch_numerics import select_trial
from benchmarks.run_linux_fp16_comparison import ROOT,configure_linux_threading
from benchmarks.run_linux_fused_w8a8_ablation import runtime_probe
from benchmarks.run_linux_paired_decode_ablation import overrides
from benchmarks.profile_linux_smooth_w8a8 import load_profile_model,teacher_inputs
from benchmarks.run_sglang_comparison import baseline,load
from benchmarks.run_gpu_roofline import event_timings,gpu_snapshot
from benchmarks.run_paired_kv_gather import paired_summary
from isocline_infer.models.experimental_decode import TILES

STAGES=("scores","probs_from_direct_scores","value_on_reference_probs","score_direct","value_direct","staged","fused")
METHODS=("paired","score_direct","value_direct","staged","fused")


def aggregate(rows):
    if len(rows)!=24 or {r["layer"] for r in rows}!=set(range(24)):
        raise ValueError("Expected all 24 layers")
    return {name:dict(exact_layers=sum(r[name]["exact"] for r in rows),
                      mismatch_elements=sum(r[name]["mismatch_elements"] for r in rows),
                      elements=sum(r[name]["elements"] for r in rows),
                      max_abs=max(r[name]["max_abs"] for r in rows),
                      max_relative_rmse=max(r[name]["relative_rmse"] for r in rows))
            for name in STAGES}


def metric(torch,a,r):
    if a.shape!=r.shape or not bool(torch.isfinite(a).all() & torch.isfinite(r).all()):
        raise RuntimeError("Invalid finite stage tensor")
    a32,r32=a.float(),r.float()
    diff=a32-r32
    return dict(exact=bool(torch.equal(a,r)),mismatch_elements=int((a!=r).sum().item()),
                elements=a.numel(),max_abs=float(diff.abs().max().item()),
                relative_rmse=float((diff.square().mean()/r32.square().mean().clamp_min(1e-12)).sqrt().item()))


def analyze_layer(torch,cache,layer,q,slots,valid,tile):
    from isocline_infer.kernels.paired_kv_gather import gather_pair,direct_gqa
    from isocline_infer.kernels.staged_gqa import (gather_one,direct_scores,direct_values,
        torch_scores,torch_probs,torch_values)
    from isocline_infer.models.paged_attention import vectorized_decode_attention
    b,w=valid.shape
    br,warps=tile
    k=cache.keys[layer].view(-1,2,64)
    v=cache.values[layer].view(-1,2,64)
    # Reference actual layout from production cache.gather.
    rk,rv=cache.gather(layer,slots)
    rk=rk.reshape(2,b,w,64).permute(1,0,2,3)
    rv=rv.reshape(2,b,w,64).permute(1,0,2,3)
    ref_s=torch_scores(q,rk,valid)
    ref_p=torch_probs(ref_s)
    ref_y=vectorized_decode_attention(q,cache,layer,(slots,valid))
    if not torch.equal(torch_values(ref_p,rv),ref_y):
        raise RuntimeError("Diagnostic reference differs from production math")
    pk,pv=gather_pair(k,v,slots,b,w,block_rows=br,head_major=True)
    if not torch.equal(pk,rk) or not torch.equal(pv,rv):
        raise RuntimeError("Paired gather lost exactness")
    if not torch.equal(gather_one(k,slots,b,w,block_rows=br),rk) or not torch.equal(
            gather_one(v,slots,b,w,block_rows=br),rv):
        raise RuntimeError("Single gather lost exactness")
    ds=direct_scores(q,k,slots,valid,warps=warps)
    valid_scores=valid[:,None,None,None,:].expand_as(ref_s)
    if not torch.equal(ds[~valid_scores],ref_s[~valid_scores]):
        raise RuntimeError("Mask disagreement")
    dp=torch_probs(ds)
    av=direct_values(ref_p,v,slots,valid,warps=warps)
    # Use real head-major caches for hybrid Torch stages, not synthetic inputs.
    score_only=torch_values(dp,pv)
    value_only=direct_values(torch_probs(torch_scores(q,pk,valid)),v,slots,valid,warps=warps)
    staged=direct_values(dp,v,slots,valid,warps=warps)
    fused=direct_gqa(q,k,v,slots,valid,warps=warps)
    return dict(layer=layer,scores=metric(torch,ds[valid_scores],ref_s[valid_scores]),
                probs_from_direct_scores=metric(torch,dp,ref_p),
                value_on_reference_probs=metric(torch,av,ref_y),
                score_direct=metric(torch,score_only,ref_y),
                value_direct=metric(torch,value_only,ref_y),
                staged=metric(torch,staged,ref_y),fused=metric(torch,fused,ref_y),
                q_absmax=float(q.abs().max().item()),score_absmax=float(ref_s[valid_scores].abs().max().item()))


def benchmark_snapshot(torch,cache,snapshot,repeats):
    from isocline_infer.models.paged_attention import vectorized_decode_attention
    from isocline_infer.models.experimental_decode import paired_attention
    from isocline_infer.kernels.paired_kv_gather import gather_pair,direct_gqa
    from isocline_infer.kernels.staged_gqa import staged_gqa,score_direct,value_direct
    slots,valid,qs=snapshot["slots"],snapshot["valid"],snapshot["q"]
    b,w=valid.shape
    br,warps=TILES[(b,w)]
    def layer_call(layer,name):
        q=qs[layer]
        k=cache.keys[layer].view(-1,2,64)
        v=cache.values[layer].view(-1,2,64)
        if name in ("reference_before","reference_after"):
            return vectorized_decode_attention(q,cache,layer,(slots,valid))
        if name=="paired":
            kk,vv=gather_pair(k,v,slots,b,w,block_rows=br,head_major=True)
            return paired_attention(torch,q,kk,vv,valid)
        if name=="fused":
            return direct_gqa(q,k,v,slots,valid,warps=warps)
        if name=="staged":
            return staged_gqa(q,k,v,slots,valid,warps=warps)
        fn=score_direct if name=="score_direct" else value_direct
        return fn(q,k,v,slots,valid,warps=warps,block_rows=br)
    result={}
    for name in ("reference_before",*METHODS,"reference_after"):
        def run():
            out=None
            for layer in range(24):
                out=layer_call(layer,name)
            return out
        result[name]={m:event_timings(torch,run,repeats,graph=m=="graph",
                        label=f"real_{b}x{w}_{name}_{m}") for m in ("graph","eager")}
    comparison={name:{m:paired_summary(result["reference_before"][m],result["reference_after"][m],
                                     result[name][m]) for m in ("graph","eager")} for name in METHODS}
    return dict(timings=result,comparison=comparison)


def collect(torch,model,prompts,teacher,b,steps,out,meta,repeats):
    from isocline_infer.engine.batch import BatchItem
    from isocline_infer.engine.batched_graph import prepare_slots
    from isocline_infer.engine.batch_executor import BatchedModelExecutor
    from isocline_infer.models import attention,qwen
    from isocline_infer.models.native_decode import decode_attention
    ex=BatchedModelExecutor(model,num_blocks=1024,block_size=16)
    if ex.decode_graphs is not None:
        raise RuntimeError("Diagnostic hook requires eager executor, no graph capture")
    states=[]
    snapshots={}
    current_step=0
    def padded(batch):
        if (len(batch.segments)==b and batch.num_tokens==b and all(
                s.query_length==1 and s.past_length>0 for s in batch.segments)):
            return prepare_slots(batch,256)
        return None
    def observe(q,cache,layer_idx,metadata):
        if current_step in steps:
            slots,valid=metadata
            if valid.shape!=(b,256):
                raise RuntimeError("Unexpected real-model metadata geometry")
            if current_step not in snapshots:
                snapshots[current_step]=dict(slots=slots.clone(),valid=valid.clone(),q={})
            snap=snapshots[current_step]
            if layer_idx in snap["q"]:
                raise RuntimeError("Unexpected duplicate eager layer")
            snap["q"][layer_idx]=q.detach().clone()
        return decode_attention(q,cache,layer_idx,metadata)
    try:
        with patch.object(qwen,"prepare_decode_batch",padded),patch.object(attention,"decode_attention",observe):
            for i in range(b):
                states.append(ex.create_request(f"real-attention-{i}"))
            ex.execute_batch([BatchItem(s,prompts[i]) for i,s in enumerate(states)],greedy=False)
            for current_step in range(1,32):
                ex.execute_batch([BatchItem(s,[teacher[current_step-1][i]]) for i,s in enumerate(states)],greedy=False)
        if any(s.length!=159 for s in states) or set(snapshots)!=set(steps):
            raise RuntimeError("Incomplete reference history")
        # Earlier selected physical slots remain valid until all requests
        # released; appending later tokens does not overwrite them.
        for step in steps:
            snap=snapshots[step]
            if set(snap["q"])!=set(range(24)):
                raise RuntimeError("Incomplete layer snapshot")
            rows=[analyze_layer(torch,ex.cache,layer,snap["q"][layer],snap["slots"],snap["valid"],TILES[(b,256)])
                  for layer in range(24)]
            key=f"c{b}_step{step}"
            r=dict(batch=b,step=step,width=256,stages=aggregate(rows))
            save(out/f"{key}_layers.json",rows)
            if step in (steps[0],steps[-1]):
                r["benchmark"]=benchmark_snapshot(torch,ex.cache,snap,repeats)
            meta["results"][key]=r
            print(json.dumps({"case":key,**r}),flush=True)
            save(out/"summary.json",meta)
    finally:
        if not ex.failed:
            for s in states:
                if not s.closed: ex.release_request(s)
            ex.clear_prefix_cache()
            ex.cache.allocator.check_invariants()
            if ex.cache.allocator.num_free!=ex.cache.num_blocks:
                raise RuntimeError("KV blocks leaked")
        del ex,snapshots
        gc.collect()
        torch.cuda.empty_cache()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-path",type=Path,required=True)
    p.add_argument("--baseline-dir",type=Path,required=True)
    p.add_argument("--numerics-dir",type=Path,required=True)
    p.add_argument("--output-dir",type=Path,required=True)
    p.add_argument("--batches",nargs="+",type=int,choices=(16,32),default=(16,32))
    p.add_argument("--steps",nargs="+",type=int,default=(1,16,31))
    p.add_argument("--repeats",type=int,default=10)
    a=p.parse_args()
    if (sys.platform!="linux" or a.output_dir.exists() or not 1<=a.repeats<=100 or
            len(set(a.batches))!=len(a.batches) or not a.steps or min(a.steps)<1 or max(a.steps)>31
            or len(set(a.steps))!=len(a.steps)):
        p.error("Linux, fresh output, unique valid batches and steps")
    configure_linux_threading()
    model_path=a.model_path.resolve(strict=True)
    manifest,prior,_=baseline(a.baseline_dir,model_path)
    trial=select_trial(manifest,1)
    q=load(a.numerics_dir/"summary.json")
    teacher=load(a.numerics_dir/"teacher_tokens.json")
    from run_isocline_infer_v2 import plan,clean_environment
    settings=plan("small-fp16",model_path=model_path)["environment"]
    settings.update(overrides("reference_before"))
    settings.update(ISOCLINE_INFER_BATCHED_GRAPH="0",ISOCLINE_INFER_PADDED_GRAPH="0",
                    ISOCLINE_INFER_VECTORIZED_DECODE="1")
    env=clean_environment(os.environ,settings)
    os.environ.clear()
    os.environ.update(env)
    import torch
    from isocline_infer.models.tokenizer import Tokenizer
    from isocline_infer.models.weight_loader import load_model
    from isocline_infer.kernels.preload import preload_cuda_extensions
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    runtime=runtime_probe()
    if runtime!=q["runtime"] or any(runtime[k]!=prior[k] for k in runtime):
        raise ValueError("Use original baseline environment")
    tok=Tokenizer(model_path)
    prompts=[list(tok.encode_chat(r["messages"])) for r in trial["requests"]]
    vocab=json.loads((model_path/"config.json").read_text())["vocab_size"]
    teacher_inputs(q,manifest,trial,prompts,teacher,model_path,vocab)
    a.output_dir.mkdir(parents=True)
    meta=dict(schema=1,scope="real reference-model Q/K/V, fixed histories, 24 distinct layers, isolated stages",
              model=str(model_path),runtime=runtime,commit=subprocess.check_output(
                  ["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
              workload_sha256=digest(manifest),teacher_sha256=digest(teacher),
              gpu_before=gpu_snapshot(),complete=False,results={})
    save(a.output_dir/"summary.json",meta)
    try:
        model=load_profile_model(torch,load_model,model_path)
        if model.w8a8_mode!="smooth_combined" or any(l.mlp.w8a8_gate_up.fused for l in model.model.layers):
            raise RuntimeError("Expected unfused smooth W8A8")
        expected=q["results"]["smooth_combined"]["calibration"]
        actual=model.w8a8_calibration
        if any(actual[k]!=expected[k] for k in ("calibration_sha256","alpha","projections","tokens")):
            raise ValueError("Calibration mismatch")
        preload_cuda_extensions()
        with torch.inference_mode():
            for b in a.batches:
                collect(torch,model,prompts,teacher,b,sorted(a.steps),a.output_dir,meta,a.repeats)
        meta["complete"]=True
        meta["locally_exact_methods"]=[name for name in ("score_direct","value_direct","staged","fused")
            if all(r["stages"][name]["exact_layers"]==24 for r in meta["results"].values())]
    except Exception as exc:
        meta["error"]=repr(exc)
        raise
    finally:
        meta["gpu_after"]=gpu_snapshot()
        save(a.output_dir/"summary.json",meta)


if __name__=="__main__":
    main()
