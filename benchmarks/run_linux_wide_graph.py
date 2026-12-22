"""Opt-in 384/512-row direct FP16 graph scaling on SM86.

Same model-generated fixed teacher histories, no prefix block sharing.
Compare direct eager vs direct graph within each width and graph vs
256-row graph at same context. No production/HTTP or competitor claim.
"""
import argparse
import gc
import json
import math
import os
from pathlib import Path
import subprocess

from benchmarks.benchmark_cross_engine import digest,save
from benchmarks.run_linux_fp16_comparison import ROOT,configure_linux_threading
from benchmarks.run_linux_attention_quality import text_windows,logit_metrics,summarize
from benchmarks.run_linux_direct_block_ablation import run_arm,qualify
from isocline_infer.models.block_table_decode import FLAG,GRAPH_FLAG,WIDE_FLAG

ROWS=(256,384,512)
CONTEXTS=(128,256)


def validate_widths(widths,contexts):
    if (not widths or 256 not in widths or len(set(widths))!=len(widths)
            or any(b not in ROWS for b in widths)
            or not contexts or len(set(contexts))!=len(contexts)
            or any(c not in CONTEXTS for c in contexts)):
        raise ValueError("Use distinct rows from 256/384/512 (include 256) and contexts 128/256")
    return tuple(sorted(widths)),tuple(contexts)


def greedy_comparison(ref,cand,sources):
    """Compare corresponding history rows, including extra physical replicas."""
    if not ref or len(ref)!=len(cand) or sources<1:
        raise ValueError("Invalid trajectories")
    b=len(ref[0]);n=len(cand[0])
    if b<sources or n<sources or n<b:
        raise ValueError("Invalid replica geometry")
    diffs=[]
    for step,(a,z) in enumerate(zip(ref,cand)):
        if len(a)!=b or len(z)!=n:
            raise ValueError("Incomplete trajectory")
        for i,t in enumerate(z):
            ai=i if i<b else i%sources
            if t!=a[ai]:
                diffs.append(dict(step=step,row=i,source=i%sources,reference=a[ai],candidate=t))
    return dict(rows=n*len(cand),mismatches=len(diffs),
                distinct_source_steps=len({(d["source"],d["step"]) for d in diffs}),
                details=diffs)


def scaling_gate(ref,cand):
    """Pair order-specific graph TPS; require same-width parity and width parity."""
    if (len(ref)!=2 or len(cand)!=2
            or any(s.get("status")!="ok" for s in ref+cand)
            or any(s.get("same_width_parity") is not True for s in ref+cand)):
        return dict(qualified=False,reason="incomplete_or_same_width_parity")
    a=[s["arms"]["graph"]["executor_output_tps"] for s in ref]
    b=[s["arms"]["graph"]["executor_output_tps"] for s in cand]
    if not all(math.isfinite(t) and t>0 for t in a+b):
        raise ValueError("Invalid TPS")
    ratio=[z/x for x,z in zip(a,b)]
    stable=max(a)/min(a)<=1.15 and max(b)/min(b)<=1.15 and max(ratio)/min(ratio)<=1.15
    parity=all(s.get("vs_256",{}).get("greedy",{}).get("mismatches")==0
               and s.get("vs_256",{}).get("probe",{}).get("diagnostic_gate") is True
               for s in cand)
    return dict(qualified=stable and parity and min(ratio)>1.05,
                stable=stable,cross_width_parity=parity,speedups=ratio,
                min_speedup=min(ratio),peak_candidate_tps=max(b))


def run_context(torch,model,tok,widths,c,a,report,persist):
    rows=text_windows(tok,c+1,a.sources)
    report.update(context=c,prompt_sha256=digest(rows),cases=[
        dict(batch=b,sweeps=[]) for b in widths])
    cases={r["batch"]:r for r in report["cases"]}
    for order_id,order in enumerate((widths,tuple(reversed(widths)))):
        graph_probes={}
        for b in order:
            profiles=("eager","graph") if order_id==0 else ("graph","eager")
            sweep=dict(order_id=order_id,width_order=list(order),order=list(profiles),
                       arms={},status="started")
            cases[b]["sweeps"].append(sweep);persist()
            probes={}
            for profile in profiles:
                arm,probe=run_arm(torch,model,rows,b,c,a.warmup,a.steps,True,
                                  graph=profile=="graph")
                sweep["arms"][profile]=arm;persist()
                if arm["status"]!="ok":
                    sweep["status"]=arm["status"];persist()
                    print("WIDE_SKIPPED",b,c,profile,arm["status"],flush=True)
                    break
                probes[profile]=probe
                print("WIDE_TIMING",b,c,order_id,profile,arm["executor_output_tps"],
                      "peak_mib",arm["peak_allocated_mib"],flush=True)
            if len(probes)!=2:
                del probes
                continue
            labels=torch.tensor([rows[i%len(rows)][c-a.warmup-a.steps] for i in range(b)],
                                dtype=torch.long)
            metrics=summarize([logit_metrics(torch,probes["eager"],probes["graph"],labels)])
            eager,graph=sweep["arms"]["eager"],sweep["arms"]["graph"]
            parity=greedy_comparison(eager["greedy"],graph["greedy"],a.sources)
            sweep.update(status="ok",quality=metrics,greedy_mismatches=parity["mismatches"],
                         same_width_parity=metrics["bitwise_exact"] and parity["mismatches"]==0,
                         speedup=graph["executor_output_tps"]/eager["executor_output_tps"],
                         greedy_quality=parity)
            # Keep just distinct source logits, not a B x vocabulary matrix.
            graph_probes[b]=probes["graph"][:a.sources].clone()
            del probes
            persist()
        if 256 in graph_probes:
            base=cases[256]["sweeps"][order_id]["arms"]["graph"]
            labels=torch.tensor([r[c-a.warmup-a.steps] for r in rows],dtype=torch.long)
            for b in widths:
                if b==256 or b not in graph_probes:
                    continue
                s=cases[b]["sweeps"][order_id]
                s["vs_256"]=dict(
                    probe=summarize([logit_metrics(torch,graph_probes[256],graph_probes[b],labels)]),
                    greedy=greedy_comparison(base["greedy"],s["arms"]["graph"]["greedy"],a.sources))
            persist()
        del graph_probes
        gc.collect();torch.cuda.empty_cache()
    base=cases[256]["sweeps"]
    for b in widths:
        s=cases[b]
        s["graph_vs_eager"]=qualify(s["sweeps"],exact=True)
        if b!=256:
            s["graph_scaling"]=scaling_gate(base,s["sweeps"])
        print("WIDE_CASE",b,c,json.dumps({k:v for k,v in s.items() if k!="sweeps"}),flush=True)
        persist()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-path",type=Path,required=True)
    p.add_argument("--output-dir",type=Path,required=True)
    p.add_argument("--rows",nargs="+",type=int,default=list(ROWS))
    p.add_argument("--contexts",nargs="+",type=int,default=list(CONTEXTS))
    p.add_argument("--sources",type=int,default=12)
    p.add_argument("--warmup",type=int,default=2)
    p.add_argument("--steps",type=int,default=12)
    a=p.parse_args()
    try:
        widths,contexts=validate_widths(a.rows,a.contexts)
    except ValueError as e:
        p.error(str(e))
    if (a.output_dir.exists() or not 2<=a.sources<=12 or not 2<=a.warmup<=8
            or not 4<=a.steps or a.warmup+a.steps+1>16):
        p.error("Fresh output, 2..12 sources, 2..8 warmup, total steps+1 <=16")
    configure_linux_threading()
    from run_isocline_infer_v2 import plan,clean_environment
    from benchmarks.run_linux_tuned_w8a8 import overrides
    from benchmarks.run_linux_fused_w8a8_ablation import runtime_probe
    from benchmarks.profile_linux_smooth_w8a8 import load_profile_model
    settings=plan("small-fp16",model_path=a.model_path)["environment"]
    settings.update(overrides("tuned"))
    settings.update(ISOCLINE_INFER_BATCHED_GRAPH="0",ISOCLINE_INFER_PADDED_GRAPH="0",
                    ISOCLINE_INFER_HIGH_CONCURRENCY_GRAPH="0",ISOCLINE_INFER_FUSED_GRAPH_METADATA="0",
                    ISOCLINE_INFER_PACKED_BATCH_METADATA="1",ISOCLINE_INFER_COMPACT_DECODE_METADATA="1",
                    ISOCLINE_INFER_VECTORIZED_DECODE="1",ISOCLINE_INFER_CHUNKED_DECODE="1",
                    ISOCLINE_INFER_CHUNKED_DECODE_ALIGNMENT="1",ISOCLINE_INFER_COLD_PREFILL_GRAPH="0",
                    ISOCLINE_INFER_W8A8_MODE="off",ISOCLINE_INFER_W8A8_GRAPH_PLAN="",
                    ISOCLINE_INFER_EXPERIMENTAL_DECODE="off",ISOCLINE_INFER_ATTENTION_PRECISION="legacy",
                    ISOCLINE_INFER_PACKED_QKV="0",ISOCLINE_INFER_PROFILE="0",
                    ISOCLINE_INFER_REUSE_GRAPH_METADATA="1",ISOCLINE_INFER_MAX_DECODE_GRAPHS="4")
    settings.update({FLAG:"0",GRAPH_FLAG:"0",WIDE_FLAG:"1"})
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
    q=dict(complete=False,scope=__doc__,runtime=runtime_probe(),model=str(a.model_path),
           commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
           sources=a.sources,warmup=a.warmup,steps=a.steps,environment=settings,contexts=[])
    def persist():save(a.output_dir/"wide_graph.json",q)
    persist()
    model=load_profile_model(torch,load_model,a.model_path)
    preload_cuda_extensions()
    if not eligible_model(model,torch):
        raise RuntimeError("Expected ordinary FP16 SM86 Qwen2.5-0.5B")
    tok=AutoTokenizer.from_pretrained(str(a.model_path),local_files_only=True)
    try:
        with torch.inference_mode():
            for c in contexts:
                report={}
                q["contexts"].append(report);persist()
                run_context(torch,model,tok,widths,c,a,report,persist)
            q["complete"]=True
    finally:
        persist()


if __name__=="__main__":
    main()
