"""Qualified experimental decode attention on unchanged smooth W8A8 weights.

Pairing must match full logits exactly. Direct GQA has a conservative
exploratory same-history logit gate plus actual next-token NLL. Serving
is bracketed, and all profiles retain the same scheduling and KV budget.
"""
import argparse
import gc
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

from benchmarks.benchmark_cross_engine import digest,save
from benchmarks.run_linux_attention_ablation import summarize
from benchmarks.run_linux_batch_numerics import select_trial,run_layout,quality_summary
from benchmarks.run_linux_fp16_comparison import ROOT,PORT,configure_linux_threading,iso_serve,run_engine
from benchmarks.run_linux_scheduler_budget import checkpoint_writer,measure_deltas
from benchmarks.run_linux_fused_w8a8_ablation import overrides as w8a8_overrides,activation as w8a8_activation,runtime_probe
from benchmarks.profile_linux_smooth_w8a8 import load_profile_model,wave
from benchmarks.run_sglang_comparison import baseline,load,validate_report
from isocline_infer.models.experimental_decode import FLAG,TILES

PROFILES=dict(reference_before="off",paired="paired",direct="direct",reference_after="off")
WIDTHS=(1,4,16,32)
CANDIDATES=("paired","direct")


def overrides(profile):
    return dict(w8a8_overrides("reference_before"), **{FLAG:PROFILES[profile]})


def activated(state,selected,required=()):
    counts=state.get("calls_by_shape",{})
    if (state.get("mode")!=selected or type(state.get("host_calls")) is not int
            or any(k not in {f"{b}x{w}" for b,w in TILES} or type(v) is not int or v<=0
                   for k,v in counts.items()) or sum(counts.values())!=state["host_calls"]):
        return False
    if selected=="off":
        return not counts
    return state["host_calls"]>0 and all(k in counts for k in required)


def logit_gate(report,selected):
    if report["checkpoints"]!=1024:
        return False
    if selected=="paired":
        return (report["exact_logit_rows"]==1024 and report["max_abs_error"]==0
                and report["top1_mismatches"]==0)
    if selected!="direct": raise ValueError("Unexpected candidate")
    margin=report["max_reference_margin_on_mismatch"]
    return (report["top1_mismatches"]<=10 and report["max_relative_rmse"]<=.01
            and report["min_cosine"]>=.9999 and report["mean_top5_overlap"]>=.99
            and (margin is None or margin<=.1))


def nll_gate(reference,candidate,selected):
    if (reference["tokens"]!=992 or candidate["tokens"]!=992
            or not all(math.isfinite(r["nll"]) for r in (reference,candidate))):
        return False
    delta=abs(candidate["nll"]-reference["nll"])
    return delta<=(1e-6 if selected=="paired" else .01)


def actual_decode_nll(torch,model,prompts,*,prefix=96):
    """Predict 31 actual next tokens after a fixed prefix; exclude prefill.

    This exercises graph decode using known next-token labels rather than
    candidate-generated histories. C32 is fixed; prefix 96 or 128 selects
    graph width 128 or 256 respectively.
    """
    from isocline_infer.engine.batch import BatchItem
    from isocline_infer.engine.batch_executor import BatchedModelExecutor
    import torch.nn.functional as F
    ex=BatchedModelExecutor(model,num_blocks=1024,block_size=16)
    states=[]
    nll_sum=0.
    tokens=0
    try:
        for i in range(32):
            states.append(ex.create_request(f"actual-nll-{i}"))
        if prefix not in (96,128) or len(prompts)!=32 or any(len(p)<prefix+32 for p in prompts):
            raise ValueError("Invalid actual-token NLL geometry")
        ex.execute_batch([BatchItem(s,p[:prefix]) for s,p in zip(states,prompts)],greedy=False)
        for step in range(prefix,prefix+31):
            logits=ex.execute_batch([BatchItem(s,[p[step]]) for s,p in zip(states,prompts)],greedy=False)
            labels=torch.tensor([p[step+1] for p in prompts],device=logits.device,dtype=torch.long)
            if logits.shape!=(32,model.config.vocab_size) or not bool(torch.isfinite(logits).all()):
                raise RuntimeError("Invalid NLL logits")
            nll_sum+=float(F.cross_entropy(logits.float(),labels,reduction="sum").item())
            tokens+=len(labels)
        graph=ex.decode_graphs.stats()
        if graph["replays"]!=31 or graph["greedy_replays"] or any(s.length!=prefix+31 for s in states):
            raise RuntimeError("Unexpected actual-token decode geometry")
        return dict(tokens=tokens,nll=nll_sum/tokens,graph=graph)
    finally:
        if not ex.failed:
            for s in states:
                if not s.closed: ex.release_request(s)
            ex.clear_prefix_cache()
            ex.cache.allocator.check_invariants()
            if ex.cache.allocator.num_free!=ex.cache.num_blocks:
                raise RuntimeError("Leaked KV blocks")
        del ex
        gc.collect()
        torch.cuda.empty_cache()


def phase_timings(torch,model,prompts,teacher):
    from isocline_infer.engine.batch_executor import BatchedModelExecutor
    ex=BatchedModelExecutor(model,num_blocks=1024,block_size=16)
    try:
        warm=wave(torch,ex,prompts,teacher,0)
        waves=[wave(torch,ex,prompts,teacher,i) for i in range(1,4)]
        if any(w["captures"]!=0 for w in waves):
            raise RuntimeError("Measured wave captured new graph")
        return dict(warmup=warm,waves=waves,
                    median_prefill_ms=statistics.median(w["prefill_ms"] for w in waves),
                    median_decode_step_ms=statistics.median(w["decode_median_ms"] for w in waves),
                    median_decode_total_ms=statistics.median(w["decode_total_ms"] for w in waves))
    finally:
        del ex
        gc.collect()
        torch.cuda.empty_cache()


def parity(model_path,manifest,prior,out,commit,previous):
    from run_isocline_infer_v2 import plan,clean_environment
    settings=plan("small-fp16",model_path=model_path)["environment"]
    settings.update(overrides("reference_before"))
    env=clean_environment(os.environ,settings)
    os.environ.clear()
    os.environ.update(env)
    import torch
    from isocline_infer.models.tokenizer import Tokenizer
    from isocline_infer.models.weight_loader import load_model
    from isocline_infer.kernels.preload import preload_cuda_extensions
    from isocline_infer.models.experimental_decode import reset_stats,stats
    from isocline_infer.models.w8a8_model import reset_stats as reset_w8a8,stats as w8a8_stats
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    runtime=runtime_probe()
    if any(runtime[k]!=prior[k] for k in runtime) or runtime!=previous["runtime"]:
        raise ValueError("Use original baseline environment")
    if (not previous.get("complete") or not previous.get("smooth") or
            previous["workload_sha256"]!=digest(manifest) or
            not previous["results"]["smooth_combined"]["numerical_gate"]):
        raise ValueError("Use validated smoothing numerics")
    trial=select_trial(manifest,1)
    tok=Tokenizer(model_path)
    prompts=[list(tok.encode_chat(q["messages"])) for q in trial["requests"]]
    if any(len(ids)!=128 for ids in prompts) or digest(prompts)!=previous["prompt_ids_sha256"]:
        raise ValueError("Prompt tokenizer parity failed")
    out.mkdir(parents=True)
    meta=dict(schema=1,model=str(model_path),runtime=runtime,commit=commit,workload_sha256=digest(manifest),
              prompt_ids_sha256=digest(prompts),scope="same smooth W8A8 weights, fixed histories, actual-token decode NLL",
              complete=False,results={c:{} for c in CANDIDATES},nll={},phase_timings={},qualified=[])
    save(out/"summary.json",meta)
    def activate(selected):
        # Never change dispatch while a previous executor/graph is alive.
        os.environ[FLAG]=selected
        reset_stats()
        reset_w8a8()
    try:
        model=load_profile_model(torch,load_model,model_path)
        if getattr(model,"w8a8_mode","off")!="smooth_combined" or any(
                layer.mlp.w8a8_gate_up.fused for layer in model.model.layers):
            raise ValueError("Expected unfused smooth combined weights")
        expected=previous["results"]["smooth_combined"]["calibration"]
        actual=model.w8a8_calibration
        if any(actual[k]!=expected[k] for k in ("calibration_sha256","alpha","projections","tokens")):
            raise ValueError("Calibration mismatch")
        meta["calibration"]=actual
        preload_cuda_extensions()
        for width in WIDTHS:
            print(f"=== FIXED-HISTORY LOGITS C{width} ===",flush=True)
            activate("off")
            with torch.inference_mode():
                teacher,ref,g0=run_layout(torch,model,prompts,32,width,width)
            if not activated(stats(),"off") or not w8a8_activation(w8a8_stats(),False):
                raise RuntimeError("Reference not active")
            for candidate in CANDIDATES:
                activate(candidate)
                with torch.inference_mode():
                    rows,g1=run_layout(torch,model,prompts,32,width,width,teacher=teacher,reference=ref)
                counts=stats()
                if not activated(counts,candidate,(f"{width}x256",)) or not w8a8_activation(w8a8_stats(),False):
                    raise RuntimeError(f"Wrong backend {counts}")
                result=quality_summary(rows,1024)
                result.update(logit_gate=logit_gate(result,candidate),activation=counts,
                              reference_graph=g0,candidate_graph=g1)
                meta["results"][candidate][str(width)]=result
                save(out/f"{candidate}_rows_c{width}.json",rows)
                save(out/"summary.json",meta)
                print(json.dumps(dict(candidate=candidate,width=width,**{
                    k:v for k,v in result.items() if k!="mismatch_rows"})),flush=True)
                del rows
            del ref
            gc.collect()
        # 'teacher' from C32 reference stays as phase benchmark input.
        for selected in ("off",*CANDIDATES):
            activate(selected)
            with torch.inference_mode():
                result=actual_decode_nll(torch,model,prompts)
            required=("32x128",) if selected!="off" else ()
            if not activated(stats(),selected,required):
                raise RuntimeError("Actual-token NLL backend mismatch")
            result["activation"]=stats()
            meta["nll"][selected]=result
            print("ACTUAL DECODE NLL",selected,json.dumps(result),flush=True)
        for candidate in CANDIDATES:
            if (all(r["logit_gate"] for r in meta["results"][candidate].values())
                    and nll_gate(meta["nll"]["off"],meta["nll"][candidate],candidate)):
                meta["qualified"].append(candidate)
        save(out/"summary.json",meta)
        for profile in ("reference_before",*meta["qualified"],"reference_after"):
            activate(PROFILES[profile])
            with torch.inference_mode():
                result=phase_timings(torch,model,prompts,teacher)
            result["activation"]=stats()
            required=("32x256",) if PROFILES[profile]!="off" else ()
            if not activated(result["activation"],PROFILES[profile],required):
                raise RuntimeError("Phase benchmark backend mismatch")
            meta["phase_timings"][profile]=result
            print("PHASE TIMINGS",profile,json.dumps(result),flush=True)
            save(out/"summary.json",meta)
        meta["complete"]=True
    except Exception as exc:
        meta["error"]=repr(exc)
        raise
    finally:
        os.environ[FLAG]="off"
        save(out/"summary.json",meta)


def verify_serving(name,metrics,*,selected=None):
    selected=PROFILES[name] if selected is None else selected
    s=metrics["scheduler"]
    kv=s["kv"]
    b=kv.get("packed_batch_metadata")
    if not b or b["builds"]!=s["iterations"] or b["int64_values"]<=0:
        raise ValueError("Expected packed batch metadata")
    g=kv["decode_graphs"]
    if g["fused_metadata_enabled"] or g["fused_metadata_updates"]:
        raise ValueError("Unexpected fused graph metadata")
    w=kv["w8a8"]
    if w["mode"]!="smooth_combined" or not w8a8_activation(w["host_calls"],False):
        raise ValueError("Expected unfused smooth W8A8")
    state=kv.get("experimental_decode",dict(mode="off",host_calls=0,calls_by_shape={}))
    if not activated(state,selected,("32x256",) if selected!="off" else ()):
        raise ValueError(f"Unexpected decode activation {state}")
    return state


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-path",type=Path,required=True)
    p.add_argument("--baseline-dir",type=Path)
    p.add_argument("--output-dir",type=Path)
    p.add_argument("--original-numerics",type=Path)
    p.add_argument("--numerics",action="store_true")
    p.add_argument("--parity-dir",type=Path)
    p.add_argument("--reverse",action="store_true",help="Reverse candidate order in the second sweep")
    p.add_argument("--port",type=int,default=PORT)
    p.add_argument("--startup-timeout",type=float,default=1200)
    p.add_argument("--cooldown-seconds",type=float,default=15)
    p.add_argument("--serve-profile",choices=PROFILES,help=argparse.SUPPRESS)
    a=p.parse_args()
    configure_linux_threading()
    if sys.platform!="linux": p.error("Linux only")
    if a.serve_profile:
        iso_serve(a.model_path,a.port,attention_overrides=overrides(a.serve_profile),batch_budget=4096)
        return
    if (a.baseline_dir is None or a.output_dir is None or a.output_dir.exists() or
            not 1<=a.port<=65535 or a.startup_timeout<=0 or a.cooldown_seconds<0):
        p.error("Require original baseline and fresh output directory")
    model=a.model_path.resolve(strict=True)
    manifest,prior,_=baseline(a.baseline_dir,model)
    commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    if a.numerics:
        if a.original_numerics is None: p.error("Require validated smoothing numerics")
        parity(model,manifest,prior,a.output_dir,commit,load(a.original_numerics/"summary.json"))
        return
    if a.parity_dir is None: p.error("Require same-commit numerical qualification")
    q=load(a.parity_dir/"summary.json")
    if (not q["complete"] or q["commit"]!=commit or q["workload_sha256"]!=digest(manifest)):
        p.error("Require complete matching numerical qualification")
    candidates=[]
    for name in CANDIDATES:
        if name in q["qualified"] and set(q["results"][name])=={str(w) for w in WIDTHS} and all(
                logit_gate(r,name) for r in q["results"][name].values()) and nll_gate(q["nll"]["off"],q["nll"][name],name):
            candidates.append(name)
    if not candidates:
        p.error("No candidate qualified; inspect numerical results")
    if a.reverse: candidates.reverse()
    profiles={n:PROFILES[n] for n in ("reference_before",*candidates,"reference_after")}
    probe=json.loads(subprocess.check_output([sys.executable,"-c",
        "import json; from benchmarks.run_linux_fused_w8a8_ablation import runtime_probe; print(json.dumps(runtime_probe()))"],
        text=True,timeout=120))
    if probe!=q["runtime"] or any(probe[k]!=prior[k] for k in probe): p.error("Runtime mismatch")
    a.output_dir.mkdir(parents=True)
    save(a.output_dir/"workload.json",manifest)
    meta=dict(schema=1,model=str(model),runtime=probe,commit=commit,workload_sha256=digest(manifest),
              profiles=profiles,batch_budget=4096,records=[],activation={},wave_metrics={},complete=False)
    reports={}
    try:
        for name in profiles:
            folder=a.output_dir/name
            cmd=[sys.executable,"-u","-m","benchmarks.run_linux_paired_decode_ablation",
                 "--serve-profile",name,"--model-path",str(model),"--port",str(a.port)]
            record=run_engine(name,model,a.port,folder,manifest,a.startup_timeout,launch_command=cmd,
                              checkpoint=checkpoint_writer(a.port,folder/"case_metrics.json"))
            meta["records"].append(record)
            reports[name]=load(folder/"report.json")
            validate_report(reports[name],manifest)
            meta["activation"][name]=verify_serving(name,load(folder/"final_server_metrics.json"))
            marker="[Isocline Infer] W8A8 calibration: "
            records=[json.loads(line.split(marker,1)[1]) for line in
                     (folder/"server.log").read_text(errors="replace").splitlines() if marker in line]
            expected=q["calibration"]
            if len(records)!=1 or any(records[0][k]!=expected[k] for k in
                    ("calibration_sha256","alpha","projections","tokens")):
                raise ValueError("Serving calibration differs from numerical run")
            meta["wave_metrics"][name]=measure_deltas(load(folder/"case_metrics.json"),reports[name])
            save(a.output_dir/"summary.json",meta)
            time.sleep(a.cooldown_seconds)
        meta["comparison"]=summarize(reports,meta["records"],profiles=profiles)
        meta["all_fixed_budget"]=all(r["fixed_budget_qualified"] for r in meta["comparison"])
        meta["complete"]=True
    except Exception as exc:
        meta["error"]=repr(exc)
        raise
    finally:
        save(a.output_dir/"summary.json",meta)
        print(json.dumps(meta,indent=2),flush=True)
    if not meta["all_fixed_budget"]:
        raise SystemExit("Fixed-budget qualification failed")


if __name__=="__main__":
    main()
