"""Opt-in W8A8 graph-only serving, with same-commit mixed-history parity.

C32 is explicitly excluded. All short/mixed prefills, padded, eager and
unmeasured graph shapes fall back to tuned W8A8. HTTP comparison is exploratory
unless fixed budgets, capacity, and stability are verified.
"""
import argparse
import gc
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

from benchmarks.benchmark_cross_engine import digest,save,compare_reports
from benchmarks.run_linux_attention_ablation import summarize
from benchmarks.run_linux_batch_numerics import select_trial,quality_summary
from benchmarks.run_linux_fp16_comparison import ROOT,PORT,configure_linux_threading,iso_serve,run_engine
from benchmarks.run_linux_fused_w8a8_ablation import runtime_probe
from benchmarks.run_linux_paired_decode_ablation import verify_serving
from benchmarks.run_linux_scheduler_budget import checkpoint_writer,measure_deltas
from benchmarks.run_linux_tuned_w8a8 import overrides as tuned_overrides,tune_activation
from benchmarks.run_linux_native_w4a8_model import candidate_nll,CAL_KEYS
from benchmarks.run_linux_g32_mlp_model import timing_gate,release
from benchmarks.run_linux_g32_mlp_selective import acceptable
from benchmarks.run_linux_w8a8_decode_selective import mixed_history,MIXED_WIDTHS
from benchmarks.run_linux_w8a8_decode_adaptive import mixed_timings
from benchmarks.run_linux_value_attention import heldout_windows
from benchmarks.profile_linux_smooth_w8a8 import load_profile_model
from benchmarks.run_sglang_comparison import baseline,load,validate_report
from isocline_infer.models.w8a8_decode_adaptive import (
    FLAG,SERVE_WIDTHS,normalize_width_plan,parse_serving_plan,activate_width_plan,check_width_calls)

PROFILES=dict(reference_before=False,adaptive=True,reference_after=False)


def qualified_plan(q):
    full=normalize_width_plan({int(k):v for k,v in q["plan"].items()})
    out={}
    for b in SERVE_WIDTHS:
        k=str(b)
        r=q["results"][k]
        nl=q["nll"][k]
        ts=q["timings"][k]
        if (not r["passed"] or not acceptable(r,1024)
                or not candidate_nll(nl["reference"],nl["adaptive"])
                or len(ts)!=2 or not check_width_calls(r["candidate_activation"]["native"],full,(b,))
                or not all(check_width_calls(t["adaptive"]["activation"]["native"],full,(b,))
                           and timing_gate(t["reference_before"]["median_decode_step_ms"],
                                t["reference_after"]["median_decode_step_ms"],
                                t["adaptive"]["median_decode_step_ms"])["passed"] for t in ts)):
            raise ValueError(f"Width {b} lacks repeated qualification")
        out[b]=full[b]
    return parse_serving_plan(json.dumps(out))


def graph_widths(graph):
    widths=set()
    for label,count in graph["replays_by_key"].items():
        if label.endswith(":w8a8"):
            key=label.split(":")
            if len(key) not in (2,3) or (len(key)==3 and key[1]!="greedy"):
                raise ValueError("Invalid native graph label")
            b,w=map(int,key[0].split("x"))
            if b not in SERVE_WIDTHS or w!=256 or type(count) is not int or count<=0:
                raise ValueError("Unqualified native graph replay")
            widths.add(b)
    return widths


def validate_activation(state,graph,plan,*,required=()):
    widths=graph_widths(graph)
    if not set(required)<=widths or not widths<=set(plan) or not check_width_calls(state,plan,widths):
        raise ValueError(f"Native graph and layer activation mismatch: {widths}")
    return sorted(widths)


def guard_history(torch,model,prompts,plan):
    """Short tails, mixed flags and padded decode must share regular graph.

    Then require a separate native graph at the same C4/context key.
    """
    from isocline_infer.engine.batch import BatchItem
    from isocline_infer.engine.batch_executor import BatchedModelExecutor
    from isocline_infer.models.w8a8_decode_model import stats
    states=[]
    ex=BatchedModelExecutor(model,num_blocks=1024,block_size=16)
    rows=[]
    try:
        states=[ex.create_request(f"guard-{i}") for i in range(4)]
        rows.append(ex.execute_batch([BatchItem(s,p) for s,p in zip(states,prompts[:4])]).cpu())
        for count,flags in ((4,[False]*4),(4,[True,False,True,False]),(3,[True]*3)):
            batch=[BatchItem(states[i],[prompts[i][0]],is_decode=flags[i]) for i in range(count)]
            rows.append(ex.execute_batch(batch).cpu())
        if graph_widths(ex.decode_graphs.stats()) or not check_width_calls(stats(model),plan,()):
            raise RuntimeError("Short or padded prefill/decodes selected native W8A8")
        graph0=ex.decode_graphs.stats()
        if graph0["replays"]!=3 or graph0["padded_replays"]!=1:
            raise RuntimeError("Guard test missed regular graph cases")
        out=ex.execute_batch([BatchItem(s,[prompts[i][1]],is_decode=True) for i,s in enumerate(states)])
        if not torch.isfinite(out).all().item():
            raise RuntimeError("Nonfinite native guard output")
        graph1=ex.decode_graphs.stats()
        if graph1["replays"]!=4:
            raise RuntimeError("Guard test missed genuine decode replay")
        validate_activation(stats(model),graph1,plan,required=(4,) if plan else ())
        if plan and graph1["captures"]!=graph0["captures"]+1:
            raise RuntimeError("Native graph must not reuse regular graph")
        return rows,graph1
    finally:
        release(ex,states)
        del ex
        gc.collect()
        torch.cuda.empty_cache()


def parity(a,manifest,prior,q,plan,commit):
    from run_isocline_infer_v2 import plan as profile,clean_environment
    settings=profile("small-fp16",model_path=a.model_path)["environment"]
    settings.update(tuned_overrides("tuned"))
    env=clean_environment(os.environ,settings)
    os.environ.clear()
    os.environ.update(env)
    import torch
    from isocline_infer.models.tokenizer import Tokenizer
    from isocline_infer.models.weight_loader import load_model
    from isocline_infer.kernels.preload import preload_cuda_extensions
    from isocline_infer.models.w8a8_decode_model import prepare,activate,stats
    from isocline_infer.models.experimental_decode import reset_stats as reset_paired
    from isocline_infer.models.w8a8_model import reset_stats as reset_w8
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    runtime=runtime_probe()
    if runtime!=q["runtime"] or any(runtime[k]!=prior[k] for k in runtime):
        raise ValueError("Runtime mismatch")
    tok=Tokenizer(a.model_path)
    prompts=[list(tok.encode_chat(r["messages"])) for r in select_trial(manifest,2)["requests"]]
    heldout=heldout_windows(tok)
    if (len(prompts)!=32 or any(len(p)!=128 for p in prompts)
            or digest(prompts)!=q["prompt_ids_sha256"] or digest(heldout)!=q["heldout_sha256"]):
        raise ValueError("Prompt mismatch")
    a.output_dir.mkdir(parents=True)
    meta=dict(complete=False,quality_passed=False,model=str(a.model_path),commit=commit,
              source_commit=q["commit"],runtime=runtime,plan=plan,workload_sha256=digest(manifest),
              prompt_ids_sha256=digest(prompts),heldout_sha256=digest(heldout),calibration=q["calibration"])
    def persist(): save(a.output_dir/"summary.json",meta)
    persist()
    model=None
    try:
        model=load_profile_model(torch,load_model,a.model_path)
        if any(model.w8a8_calibration[k]!=q["calibration"][k] for k in CAL_KEYS):
            raise ValueError("Calibration mismatch")
        preload_cuda_extensions()
        keys=set(model.state_dict())
        added=prepare(model)
        if set(model.state_dict())!=keys or added!=q["additional_bytes"]:
            raise RuntimeError("Unexpected packed cache")
        meta["additional_bytes"]=added
        def choose(candidate):
            activate_width_plan(model,plan if candidate else {},graph_only=True)
            reset_paired()
            reset_w8()
        with torch.inference_mode():
            choose(False)
            ref_guard,g0=guard_history(torch,model,prompts,{})
            choose(True)
            got_guard,g1=guard_history(torch,model,prompts,plan)
            meta["guard"]=dict(passed=all(torch.equal(x,y) for x,y in zip(ref_guard,got_guard)),
                               reference_graph=g0,candidate_graph=g1)
            persist()
            if not meta["guard"]["passed"]:
                raise RuntimeError("Guarded prefill logits changed")
            choose(False)
            teacher,ref,g0=mixed_history(torch,model,prompts)
            validate_activation(stats(model),g0,{})
            choose(True)
            rows,g1=mixed_history(torch,model,prompts,teacher=teacher,reference=ref)
            validate_activation(stats(model),g1,plan,required=SERVE_WIDTHS)
            r=quality_summary(rows,1024)
            r["passed"]=acceptable(r,1024)
            meta["mixed"]=dict(quality=r,reference_graph=g0,candidate_graph=g1)
            save(a.output_dir/"mixed_rows.json",rows)
            del ref,rows,got_guard,ref_guard
            gc.collect()
            persist()
            print("GRAPH MIXED QUALITY",r["passed"],r["max_relative_rmse"],r["min_cosine"],flush=True)
            nl={}
            for name,candidate in (("reference",False),("adaptive",True)):
                choose(candidate)
                nl[name]=mixed_history(torch,model,heldout,actual=True)
                validate_activation(stats(model),nl[name]["graph"],plan if candidate else {},
                                    required=SERVE_WIDTHS if candidate else ())
            nl["passed"]=candidate_nll(nl["reference"],nl["adaptive"])
            meta["nll"]=nl
            meta["quality_passed"]=r["passed"] and nl["passed"] and meta["guard"]["passed"]
            persist()
            print("GRAPH MIXED NLL",nl["passed"],nl["adaptive"]["nll"]-nl["reference"]["nll"],flush=True)
            if meta["quality_passed"]:
                ts=[]
                meta["timings"]=ts
                for _ in range(2):
                    t={}
                    ts.append(t)
                    for name,candidate in (("reference_before",False),("adaptive",True),("reference_after",False)):
                        choose(candidate)
                        t[name]=mixed_timings(torch,model,prompts,teacher)
                        # mixed_timings owns the graph executor, but host counts must match exactly.
                        if not check_width_calls(stats(model),plan if candidate else {},MIXED_WIDTHS):
                            raise RuntimeError("Mixed greedy activation mismatch")
                        print("GRAPH TIMING",name,t[name]["median_step_tokens_per_second"],flush=True)
                        persist()
                    t["gate"]=timing_gate(t["reference_before"]["median_decode_step_ms"],
                         t["reference_after"]["median_decode_step_ms"],t["adaptive"]["median_decode_step_ms"])
                    persist()
                meta["mixed_performance_passed"]=all(t["gate"]["passed"] for t in ts)
        meta["complete"]=True
    except Exception as e:
        meta["error"]=repr(e)
        raise
    finally:
        if model is not None and hasattr(model,"w8a8_decode_mode"):
            activate(model,"off")
        persist()


def serving_deltas(snapshots,report):
    rows=measure_deltas(snapshots,report)
    by_case={(s["case"],s["phase"]):s["metrics"]["scheduler"]["kv"]["decode_graphs"] for s in snapshots}
    for row in rows:
        a,b=(by_case[(row["case"],p)]["replays_by_key"] for p in ("after_warmup","after_measured"))
        d={k:v-a.get(k,0) for k,v in b.items()}
        if any(v<0 for v in d.values()):
            raise ValueError("Replay count decreased")
        row["native_graph_replays"]={k:v for k,v in d.items() if k.endswith(":w8a8") and v}
        row["native_decode_rows"]=sum(int(k.split("x")[0])*v for k,v in row["native_graph_replays"].items())
    return rows


def serve_comparison(a,manifest,prior,q,plan,commit,historical):
    a.output_dir.mkdir(parents=True)
    meta=dict(complete=False,model=str(a.model_path),workload_sha256=digest(manifest),commit=commit,
              source_commit=q["commit"],plan=plan,batch_budget=4096,records=[],activation={},wave_metrics={})
    def persist(): save(a.output_dir/"summary.json",meta)
    persist()
    save(a.output_dir/"workload.json",manifest)
    try:
        child=[sys.executable,"-u","-m","benchmarks.run_linux_w8a8_graph_serving","--parity-only",
               "--model-path",str(a.model_path),"--baseline-dir",str(a.baseline_dir),
               "--adaptive-proof",str(a.adaptive_proof),"--output-dir",str(a.output_dir/"parity")]
        subprocess.check_call(child,cwd=ROOT)
        proof=load(a.output_dir/"parity"/"summary.json")
        if (not proof["complete"] or not proof["quality_passed"] or proof["commit"]!=commit
                or proof["source_commit"]!=q["commit"] or proof["plan"]!=json.loads(json.dumps(plan))):
            raise RuntimeError("Same-commit graph quality gate failed")
        meta["parity"]=dict(quality_passed=True,mixed_performance_passed=proof.get("mixed_performance_passed",False))
        persist()
        # Even if a performance repeat misses its gate, collect experimental
        # HTTP data without promoting it to a quality/performance claim.
        reports={}
        for name,enabled in PROFILES.items():
            folder=a.output_dir/name
            cmd=[sys.executable,"-u","-m","benchmarks.run_linux_w8a8_graph_serving",
                 "--serve-profile",name,"--model-path",str(a.model_path),"--port",str(a.port)]
            if enabled:
                cmd.extend(["--graph-plan",json.dumps(plan)])
            rec=run_engine(name,a.model_path,a.port,folder,manifest,a.startup_timeout,launch_command=cmd,
                           checkpoint=checkpoint_writer(a.port,folder/"case_metrics.json"))
            meta["records"].append(rec)
            reports[name]=load(folder/"report.json")
            validate_report(reports[name],manifest)
            metrics=load(folder/"final_server_metrics.json")
            paired=verify_serving(name,metrics,selected="paired")
            kv=metrics["scheduler"]["kv"]
            w=kv["w8a8"]
            if (not tune_activation(w["tuned_gemm"],w["host_calls"],True,("head:1","head:32","gate_up:32"))
                    or metrics["idle_coalesce"]["configured_ms"]!=0):
                raise RuntimeError("Unexpected tuned reference or candidate activation")
            g=kv["decode_graphs"]
            widths=graph_widths(g)
            if enabled:
                state=kv["w8a8_decode"]
                validate_activation(state,g,plan)
                if not widths:
                    raise RuntimeError("Candidate never replayed native graph")
            elif widths or "w8a8_decode" in kv:
                raise RuntimeError("Reference used native graph")
            lines=(folder/"server.log").read_text(errors="replace").splitlines()
            marker="[Isocline Infer] W8A8 calibration: "
            cal=[json.loads(s.split(marker,1)[1]) for s in lines if marker in s]
            if len(cal)!=1 or any(cal[0][k]!=q["calibration"][k] for k in CAL_KEYS):
                raise RuntimeError("Serving calibration mismatch")
            marker="[Isocline Infer] W8A8 graph plan: "
            plans=[json.loads(s.split(marker,1)[1]) for s in lines if marker in s]
            if enabled:
                if plans!=[dict(plan=json.loads(json.dumps(plan)),additional_bytes=proof["additional_bytes"])]:
                    raise RuntimeError("Serving graph plan mismatch")
            elif plans:
                raise RuntimeError("Reference graph plan marker found")
            meta["activation"][name]=dict(paired=paired,tuned=w,native_widths=sorted(widths))
            meta["wave_metrics"][name]=serving_deltas(load(folder/"case_metrics.json"),reports[name])
            persist()
            time.sleep(a.cooldown_seconds)
        meta["comparison"]=summarize(reports,meta["records"],profiles=PROFILES)
        meta["all_fixed_budget"]=all(r["fixed_budget_qualified"] for r in meta["comparison"])
        meta["historical_vllm_context"]=compare_reports(dict(adaptive=reports["adaptive"],vllm=historical["vllm"]))
        meta["historical_vllm_note"]="Historical, not a fresh matched-profile comparison (different batch budget/precision and run time)."
        meta["complete"]=True
    except Exception as e:
        meta["error"]=repr(e)
        raise
    finally:
        persist()
        print("GRAPH SERVING COMPLETE",meta["complete"],"FIXED BUDGET",meta.get("all_fixed_budget"),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-path",type=Path,required=True)
    for name in ("baseline-dir","adaptive-proof","output-dir"):
        p.add_argument("--"+name,type=Path)
    p.add_argument("--port",type=int,default=PORT)
    p.add_argument("--startup-timeout",type=float,default=1200)
    p.add_argument("--cooldown-seconds",type=float,default=15)
    p.add_argument("--parity-only",action="store_true",help=argparse.SUPPRESS)
    p.add_argument("--serve-profile",choices=PROFILES,help=argparse.SUPPRESS)
    p.add_argument("--graph-plan",help=argparse.SUPPRESS)
    a=p.parse_args()
    if sys.platform!="linux": p.error("Linux only")
    configure_linux_threading()
    if a.serve_profile:
        enabled=PROFILES[a.serve_profile]
        if enabled!=bool(a.graph_plan):
            p.error("Expected graph plan only for adaptive profile")
        settings=tuned_overrides("tuned")
        settings[FLAG]=json.dumps(parse_serving_plan(a.graph_plan)) if enabled else ""
        iso_serve(a.model_path,a.port,attention_overrides=settings,batch_budget=4096)
        return
    if (not a.baseline_dir or not a.adaptive_proof or not a.output_dir or a.output_dir.exists()
            or not 1<=a.port<=65535 or not math.isfinite(a.startup_timeout) or a.startup_timeout<=0
            or not math.isfinite(a.cooldown_seconds) or a.cooldown_seconds<0):
        p.error("Require baseline, adaptive proof and fresh output")
    a.model_path=a.model_path.resolve(strict=True)
    manifest,prior,historical=baseline(a.baseline_dir,a.model_path)
    q=load(a.adaptive_proof/"summary.json")
    if (q["complete"] is not True or q["model"]!=str(a.model_path) or q["workload_sha256"]!=digest(manifest)
            or any(q["runtime"][k]!=prior[k] for k in q["runtime"])):
        p.error("Adaptive proof does not match baseline")
    commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    for sha in (q["commit"],q["source_commit"],*q["source_commits"].values()):
        subprocess.check_call(["git","merge-base","--is-ancestor",sha,commit],cwd=ROOT)
    plan=qualified_plan(q)
    if a.parity_only:
        parity(a,manifest,prior,q,plan,commit)
    else:
        serve_comparison(a,manifest,prior,q,plan,commit,historical)


if __name__=="__main__":
    main()
