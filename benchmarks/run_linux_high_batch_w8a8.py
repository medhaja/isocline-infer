"""Experimental high-batch direct graph MLP-only W8A8 ablation.

Retain all FP16 parameters and baseline prefill. Quantized tensors live
outside the model; override only MLP forward in each isolated executor arm
after prefill, and restore it after graph teardown. No production dispatch.
Timing: AB/BA-like three-arm reversed order, fixed real teacher tokens.
Quality: separate all-logit graph trajectory on the same teacher histories;
all replica top1 margins/NLL, full-logit metrics on each distinct source.
"""
import argparse
from contextlib import contextmanager, ExitStack
import gc
import json
import math
import os
from pathlib import Path
import subprocess
from unittest.mock import patch

from benchmarks.benchmark_cross_engine import save, digest
from benchmarks.run_linux_fp16_comparison import ROOT, configure_linux_threading
from benchmarks.run_linux_attention_quality import text_windows, logit_metrics, summarize
from benchmarks.run_linux_direct_block_ablation import run_arm, compare_margins, parse_cases

PROFILES=("reference","gate","both")
GATE_TILE=(64,64,64,4,3)
ROWS=(128,256)


def check_counts(counts,profile,captures,layers=24):
    if profile not in PROFILES or captures not in (1,2):
        raise ValueError("Invalid graph proof")
    expected=3*captures
    return counts==[[expected if profile!="reference" else 0,
                     expected if profile=="both" else 0] for _ in range(layers)]


def timing_gate(sweeps,profile,*,profiles=PROFILES):
    if not profiles or profiles[0]!="reference" or len(set(profiles))!=len(profiles) or profile not in profiles[1:]:
        raise ValueError("Invalid comparison profiles")
    if len(sweeps)!=2 or any(set(r)!=set(profiles) for r in sweeps):
        return dict(speed_qualified=False)
    if any(a.get("status")!="ok" for r in sweeps for a in r.values()):
        return dict(speed_qualified=False)
    ref=[r["reference"]["executor_output_tps"] for r in sweeps]
    cand=[r[profile]["executor_output_tps"] for r in sweeps]
    if not all(math.isfinite(x) and x>0 for x in ref+cand):
        raise ValueError("Invalid timing")
    speeds=[c/r for c,r in zip(cand,ref)]
    stable=max(ref)/min(ref)<=1.15 and max(cand)/min(cand)<=1.15
    return dict(speedups=speeds,min_speedup=min(speeds),max_speedup=max(speeds),stable=stable,
                speed_qualified=stable and min(speeds)>1.05 and max(speeds)/min(speeds)<=1.15)


def quality_gate(full,margin,*,expected_unique,expected_rows):
    # Preserve the direct-block FP16 diagnostic gate even for quantized
    # experiments. Report speed independently of this conservative gate.
    return (full["rows"]==expected_unique and margin["rows"]==expected_rows
            and full["diagnostic_gate"] is True and margin["mismatches"]==0
            and abs(margin["nll_delta"])<=.01)


class PreparedMLP:
    """Standalone experimental cache; not installed as a model submodule."""
    def __init__(self,torch,mlp,gate_scale,down_scale):
        from isocline_infer.kernels.w8a8_triton import quantize_weights
        from isocline_infer.kernels.w8a8_fused_swiglu import fused_gate_up
        from isocline_infer.kernels.w8a8_intmm import intmm
        self.mlp=mlp
        self.torch=torch
        self.fused=fused_gate_up
        self.intmm=intmm
        gw=torch.cat((mlp.gate_proj.weight,mlp.up_proj.weight),dim=0)
        self.gw,self.gs=quantize_weights(gw,input_scale=gate_scale)
        self.dw,self.ds=quantize_weights(mlp.down_proj.weight,input_scale=down_scale)
        self.gi=gate_scale.reciprocal().contiguous()
        self.di=down_scale.reciprocal().contiguous()
        self.weights=tuple(m.weight for m in (mlp.gate_proj,mlp.up_proj,mlp.down_proj))
        self.versions=tuple(w._version for w in self.weights)

    def valid(self):
        weights=tuple(m.weight for m in (self.mlp.gate_proj,self.mlp.up_proj,self.mlp.down_proj))
        return all(w is old and w._version==v and not w.requires_grad
                   for w,old,v in zip(weights,self.weights,self.versions))

    @property
    def bytes(self):
        return sum(t.numel()*t.element_size() for t in (self.gw,self.gs,self.gi,self.dw,self.ds,self.di))

    def run(self,x,profile,rows,counter):
        if (profile not in ("gate","both") or rows not in ROWS or self.mlp.training
                or self.torch.is_grad_enabled() or not self.valid()
                or not x.is_cuda or x.dtype!=self.torch.float16 or x.device!=self.gw.device
                or not x.is_contiguous() or x.shape!=(1,rows,896)):
            raise RuntimeError("Experimental high-batch MLP input ineligible")
        gate=self.fused(x,self.gw,self.gs,tile=GATE_TILE,inverse_scale=self.gi)
        counter[0]+=1
        if profile=="both":
            y=self.intmm(gate,self.dw,self.ds,inverse_scale=self.di)
            counter[1]+=1
            return y
        return self.mlp.down_proj(gate)


@contextmanager
def override(prepared,profile,rows,counts,*,profiles=PROFILES):
    if profile not in profiles or rows not in ROWS or len(counts)!=len(prepared):
        raise ValueError("Invalid high-batch experiment")
    with ExitStack() as stack:
        if profile!="reference":
            for cache,counter in zip(prepared,counts):
                def forward(x,cache=cache,counter=counter):
                    return cache.run(x,profile,rows,counter)
                stack.enter_context(patch.object(cache.mlp,"forward",forward))
        yield


def arm(torch,model,prepared,rows,b,c,warmup,steps,profile,*,diagnostic=False,observe=None,
        profiles=PROFILES,count_validator=check_counts):
    counts=[[0,0] for _ in prepared]
    result,probe=run_arm(torch,model,rows,b,c,warmup,steps,True,graph=True,
                         diagnostic=diagnostic,observe=observe,
                         mlp_override=override(prepared,profile,b,counts,profiles=profiles))
    if result["status"]=="ok" and not count_validator(counts,profile,1 if diagnostic else 2):
        raise RuntimeError(f"Unexpected per-layer graph capture counts: {counts}")
    result["mlp_calls"]=counts
    return result,probe


def run_case(torch,model,prepared,tok,b,c,a,case,persist,*,profiles=PROFILES,
             arm_runner=arm,rows_builder=text_windows):
    rows=rows_builder(tok,c+1,a.sources)
    case.update(prompt_sha256=digest(rows),timings=[],qualification={},diagnostics={})
    for order in (profiles,tuple(reversed(profiles))):
        sweep=dict(order=list(order),arms={})
        case["timings"].append(sweep);persist()
        probes={}
        for profile in order:
            result,probe=arm_runner(torch,model,prepared,rows,b,c,a.warmup,a.steps,profile)
            sweep["arms"][profile]=result
            persist()
            if result["status"]!="ok":
                return
            probes[profile]=probe
            print("HIGH_BATCH_TIMING",b,c,profile,result["executor_output_tps"],flush=True)
        labels=torch.tensor([rows[i%len(rows)][c-a.warmup-a.steps] for i in range(b)],dtype=torch.long)
        for profile in profiles[1:]:
            ref,cand=sweep["arms"]["reference"],sweep["arms"][profile]
            result=dict(probe=summarize([logit_metrics(torch,probes["reference"],probes[profile],labels)]),
                        greedy_mismatches=sum(x!=y for s,t in zip(ref["greedy"],cand["greedy"])
                                              for x,y in zip(s,t)))
            cand["vs_reference"]=result
        del probes
        persist()
    for profile in profiles[1:]:
        case["qualification"][profile]=timing_gate([r["arms"] for r in case["timings"]],profile,profiles=profiles)
    persist()
    # Separately capture ALL logit steps; store only one row per distinct
    # source, but compare margin and actual-label NLL across all physical rows.
    ref_logits=[]
    def ref_observe(step,logits,labels):
        if step!=len(ref_logits):
            raise RuntimeError("Reference observation order mismatch")
        ref_logits.append((logits[:a.sources].detach().cpu(),list(labels[:a.sources])))
    reference,probe=arm_runner(torch,model,prepared,rows,b,c,a.warmup,a.steps,"reference",
                       diagnostic=True,observe=ref_observe)
    del probe
    case["diagnostics"]["reference"]=reference
    persist()
    if reference["status"]!="ok":
        return
    expected=a.warmup+a.steps+1
    if len(ref_logits)!=expected:
        raise RuntimeError("Incomplete reference observation")
    for profile in profiles[1:]:
        full=[]
        def observe(step,logits,labels):
            if step!=len(full) or list(labels[:a.sources])!=ref_logits[step][1]:
                raise RuntimeError("Candidate observation order/label mismatch")
            full.append(logit_metrics(torch,ref_logits[step][0],
                        logits[:a.sources].detach().cpu(),
                        torch.tensor(labels[:a.sources],dtype=torch.long)))
        result,probe=arm_runner(torch,model,prepared,rows,b,c,a.warmup,a.steps,profile,
                         diagnostic=True,observe=observe)
        del probe
        case["diagnostics"][profile]=result
        persist()
        if result["status"]!="ok":
            continue
        metrics=summarize(full)
        margin=compare_margins(reference["diagnostic_rows"],result["diagnostic_rows"],a.sources)
        qualification=case["qualification"][profile]
        timed_ok=all(s["arms"][profile]["vs_reference"]["probe"]["diagnostic_gate"]
                     and s["arms"][profile]["vs_reference"]["greedy_mismatches"]==0
                     for s in case["timings"])
        quality=quality_gate(metrics,margin,expected_unique=expected*a.sources,expected_rows=expected*b)
        qualification.update(diagnostic_quality=quality,timing_quality=timed_ok,
                             experiment_qualified=quality and timed_ok and qualification["speed_qualified"])
        result.update(distinct_source_logits=metrics,all_row_margin=margin)
        print("HIGH_BATCH_QUALITY",b,c,profile,json.dumps(dict(qualification=qualification,
                  logit_metrics=metrics,margin={k:v for k,v in margin.items() if k!="details"})),flush=True)
        persist()
    del ref_logits
    gc.collect();torch.cuda.empty_cache()


def prepare_caches(torch,model,scales):
    with torch.no_grad():
        return [PreparedMLP(torch,l.mlp,scales[f"{i}.gate_up"],scales[f"{i}.down"])
                for i,l in enumerate(model.model.layers)]


def main(*,scope=__doc__,profiles=PROFILES,prepare=prepare_caches,arm_runner=arm,
         rows_builder=text_windows,report_name="high_batch.json",case_fn=run_case,
         calibration_mode="smooth_mlp",allowed_rows=ROWS):
    p=argparse.ArgumentParser(description=scope)
    p.add_argument("--model-path",type=Path,required=True)
    p.add_argument("--output-dir",type=Path,required=True)
    p.add_argument("--cases",nargs="+",default=["128:256","256:256","256:512"])
    p.add_argument("--sources",type=int,default=12)
    p.add_argument("--warmup",type=int,default=2)
    p.add_argument("--steps",type=int,default=8)
    a=p.parse_args()
    cases=parse_cases(a.cases)
    if (a.output_dir.exists() or any(b not in allowed_rows for b,c in cases)
            or not 2<=a.sources<=12 or not 2<=a.warmup<=8 or not 4<=a.steps
            or a.warmup+a.steps+1>16):
        p.error(f"Fresh output, rows {allowed_rows}, 2..12 sources and 5..16 graph steps required")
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
                    ISOCLINE_INFER_CHUNKED_DECODE_ALIGNMENT="1",ISOCLINE_INFER_COLD_PREFILL_GRAPH="0",
                    ISOCLINE_INFER_W8A8_MODE="off",ISOCLINE_INFER_W8A8_GRAPH_PLAN="",
                    ISOCLINE_INFER_EXPERIMENTAL_DECODE="off",ISOCLINE_INFER_ATTENTION_PRECISION="legacy",
                    ISOCLINE_INFER_PACKED_QKV="0",ISOCLINE_INFER_PROFILE="0",
                    ISOCLINE_INFER_BLOCK_TABLE_GQA="0",ISOCLINE_INFER_BLOCK_TABLE_GQA_GRAPH="0",
                    ISOCLINE_INFER_REUSE_GRAPH_METADATA="1",ISOCLINE_INFER_MAX_DECODE_GRAPHS="4")
    env=clean_environment(os.environ,settings)
    os.environ.clear();os.environ.update(env)
    import torch
    from transformers import AutoTokenizer
    from isocline_infer.models.weight_loader import load_model
    from isocline_infer.kernels.preload import preload_cuda_extensions
    from isocline_infer.models.block_table_decode import eligible_model
    from isocline_infer.models.w8a8_smoothing import calibrate
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0)!=(8,6):
        raise RuntimeError("SM86 CUDA required")
    a.output_dir.mkdir(parents=True)
    q=dict(complete=False,scope=scope,runtime=runtime_probe(),model=str(a.model_path),profiles=list(profiles),
           commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
           sources=a.sources,warmup=a.warmup,steps=a.steps,environment=settings,cases=[])
    def persist():save(a.output_dir/report_name,q)
    persist()
    model=load_profile_model(torch,load_model,a.model_path)
    preload_cuda_extensions()
    if not eligible_model(model,torch):
        raise RuntimeError("Expected ordinary FP16 SM86 model")
    scales,calibration=calibrate(model,a.model_path,calibration_mode)
    q["calibration"]=calibration
    prepared=prepare(torch,model,scales)
    q["additional_quantized_bytes"]=sum(p.bytes for p in prepared)
    if not eligible_model(model,torch):
        raise RuntimeError("Cache must not change model eligibility")
    del scales
    tok=AutoTokenizer.from_pretrained(str(a.model_path),local_files_only=True)
    try:
        with torch.inference_mode():
            for b,c in cases:
                case=dict(batch=b,context=c)
                q["cases"].append(case);persist()
                case_fn(torch,model,prepared,tok,b,c,a,case,persist,profiles=profiles,
                         arm_runner=arm_runner,rows_builder=rows_builder)
            q["complete"]=True
    finally:
        persist()


if __name__=="__main__":
    main()
