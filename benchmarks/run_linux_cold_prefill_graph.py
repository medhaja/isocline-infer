"""Exact cold-prefill CUDA Graph qualification and HTTP ablation.

Both profiles use the prior W8A8 C1/C4 decode policy, excluding C16 after
its measured graph-capture regression. Only cold prefill graph reuse changes.
Exact same-layout logits, KV contents, greedy IDs and subsequent decode are
checked before HTTP. The first capture latency is reported separately.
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
from benchmarks.run_linux_batch_numerics import select_trial
from benchmarks.run_linux_fp16_comparison import ROOT,PORT,configure_linux_threading,iso_serve,run_engine
from benchmarks.run_linux_fused_w8a8_ablation import runtime_probe
from benchmarks.run_linux_paired_decode_ablation import verify_serving
from benchmarks.run_linux_scheduler_budget import checkpoint_writer,measure_deltas
from benchmarks.run_linux_tuned_w8a8 import overrides as tuned_overrides,tune_activation
from benchmarks.run_linux_w8a8_graph_serving import validate_activation,graph_widths
from benchmarks.run_linux_native_w4a8_model import CAL_KEYS
from benchmarks.run_linux_g32_mlp_model import release,timing_gate
from benchmarks.profile_linux_smooth_w8a8 import load_profile_model
from benchmarks.run_sglang_comparison import baseline,load,validate_report
from isocline_infer.engine.cold_prefill_graph import FLAG,BATCHES,WIDTH,MAX_GRAPHS
from isocline_infer.models.w8a8_decode_adaptive import FLAG as W8_FLAG,parse_serving_plan

PROFILES=dict(reference_before=False,cold_graph=True,reference_after=False)
LABELS={f"{b}x{WIDTH}:{mode}" for b in BATCHES for mode in ("greedy","logits")}


def extract_plan(q):
    if not q["complete"] or not q["all_fixed_budget"] or not q["parity"]["quality_passed"]:
        raise ValueError("Require completed prior adaptive HTTP proof")
    for b in BATCHES:
        rows=[r for r in q["comparison"] if r["concurrency"]==b and r["prompt_tokens"]==WIDTH]
        if (len(rows)!=1 or not rows[0]["fixed_budget_qualified"] or not rows[0]["capacity_matched"]
                or not rows[0]["reference_stable"] or rows[0]["engines"]["adaptive"]["speedup_vs_reference"]<=1.10
                or b not in q["activation"]["adaptive"]["native_widths"]):
            raise ValueError(f"Prior C{b} serving gain not established")
    return parse_serving_plan(json.dumps({str(b):q["plan"][str(b)] for b in BATCHES}))


def settings(plan,enabled):
    env=tuned_overrides("tuned")
    env.update({W8_FLAG:json.dumps(plan),FLAG:"1" if enabled else "0"})
    return env


def validate_cold_stats(g):
    counts=g["replays_by_key"]
    if (not set(counts)<=LABELS or any(type(v) is not int or v<=0 for v in counts.values())
            or g["replays"]!=sum(counts.values())
            or g["rows"]!=sum(int(k.split("x")[0])*WIDTH*v for k,v in counts.items())
            or g["captures"]!=g["registry_size"] or g["registry_size"]>MAX_GRAPHS
            or g["capacity"]!=MAX_GRAPHS or g["captures"]!=len(counts)):
        raise ValueError("Cold prefill accounting mismatch")
    return counts


def tensor_equal(torch,x,y):
    if x.shape!=y.shape or x.dtype!=y.dtype:
        return False
    if x.dtype==torch.float16:
        return bool(torch.equal(x.contiguous().view(torch.int16),y.contiguous().view(torch.int16)))
    return bool(torch.equal(x,y))


def waves(torch,model,pools,b,greedy,enabled,repeats):
    from isocline_infer.engine.batch import BatchItem
    from isocline_infer.engine.batch_executor import BatchedModelExecutor
    os.environ[FLAG]="1" if enabled else "0"
    ex=BatchedModelExecutor(model,num_blocks=1024,block_size=16)
    rows=[]
    measured=[]
    maps=[]
    retained=None
    captured_copy=None
    try:
        for w in range(repeats+1):
            prompts=pools[w%2][:b]
            states=[]
            try:
                for i in range(b):
                    states.append(ex.create_request(f"cold-{w}-{i}"))
                torch.cuda.synchronize()
                start=time.perf_counter()
                out=ex.execute_batch([BatchItem(s,p) for s,p in zip(states,prompts)],greedy=greedy)
                torch.cuda.synchronize()
                ms=(time.perf_counter()-start)*1000
                measured.append(ms)
                if out.shape!=((b,) if greedy else (b,model.config.vocab_size)) or not torch.isfinite(out).all().item():
                    raise RuntimeError("Invalid prefill output")
                if any(s.length!=WIDTH for s in states):
                    raise RuntimeError("Invalid cold KV length")
                maps.append(tuple(tuple(s.block_table) for s in states))
                if w<2:
                    # Verify all physical KV writes, not just final logits.
                    logits=out.cpu().clone()
                    slots=ex.cache.slot_mapping(states[0],0,WIDTH)
                    if b>1:
                        slots=torch.cat([ex.cache.slot_mapping(s,0,WIDTH) for s in states])
                    kv=tuple(t.cpu() for layer in range(model.config.num_hidden_layers)
                             for t in ex.cache.gather(layer,slots))
                    if not all(torch.isfinite(t).all().item() for t in kv):
                        raise RuntimeError("Nonfinite cached prefill KV")
                    nxt=ex.execute_batch([BatchItem(s,[p[0]],is_decode=True) for s,p in zip(states,prompts)],
                                         greedy=greedy)
                    if not torch.isfinite(nxt).all().item() or any(s.length!=WIDTH+1 for s in states):
                        raise RuntimeError("Invalid continuation")
                    rows.append((logits,kv,nxt.cpu().clone()))
                    if w==0:
                        retained=out
                        captured_copy=logits
                    elif not tensor_equal(torch,retained.cpu(),captured_copy):
                        raise RuntimeError("Graph replay overwrote previously returned output")
            finally:
                release(ex,states)
        if len(set(maps))!=len(maps):
            raise RuntimeError("Allocator did not exercise fresh physical slot mappings")
        graph=ex.memory_stats().get("cold_prefill_graphs")
        if enabled:
            counts=validate_cold_stats(graph)
            key=f"{b}x{WIDTH}:"+("greedy" if greedy else "logits")
            if counts!={key:repeats+1} or graph["captures"]!=1:
                raise RuntimeError("Expected one capture and recurrent prefill graph replays")
        elif graph is not None:
            raise RuntimeError("Cold graph unexpectedly enabled")
        return rows,dict(first_ms=measured[0],warm_ms=measured[1:],
                         median_ms=statistics.median(measured[1:]),cold_graph=graph)
    finally:
        del ex
        gc.collect()
        torch.cuda.empty_cache()


def parity(a,manifest,proof,prior,plan,commit):
    from run_isocline_infer_v2 import plan as profile,clean_environment
    env=profile("small-fp16",model_path=a.model_path)["environment"]
    env.update(settings(plan,False))
    env=clean_environment(os.environ,env)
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
    if runtime!=proof["runtime"] or any(runtime[k]!=prior[k] for k in runtime):
        raise ValueError("Runtime mismatch")
    tok=Tokenizer(a.model_path)
    pools=[[list(tok.encode_chat(r["messages"])) for r in select_trial(manifest,i)["requests"]] for i in (1,2)]
    if any(len(p)!=WIDTH for pool in pools for p in pool) or pools[0]==pools[1]:
        raise ValueError("Unexpected prompt geometry")
    a.output_dir.mkdir(parents=True)
    q=dict(complete=False,exact=False,commit=commit,runtime=runtime,model=str(a.model_path),
           workload_sha256=digest(manifest),prompt_sha256=[digest(p) for p in pools],
           plan=plan,calibration=proof["calibration"],results={})
    def persist(): save(a.output_dir/"summary.json",q)
    persist()
    try:
        model=load_profile_model(torch,load_model,a.model_path)
        if any(model.w8a8_calibration[k]!=proof["calibration"][k] for k in CAL_KEYS):
            raise ValueError("Calibration mismatch")
        preload_cuda_extensions()
        with torch.inference_mode():
            for b in BATCHES:
                for greedy in (False,True):
                    key=f"{b}x{WIDTH}:"+("greedy" if greedy else "logits")
                    r={}
                    q["results"][key]=r
                    for name,enabled in PROFILES.items():
                        rows,t=waves(torch,model,pools,b,greedy,enabled,repeats=5)
                        r[name]=t
                        if name=="reference_before":
                            ref=rows
                        else:
                            checks=[]
                            for (a0,k0,d0),(a1,k1,d1) in zip(ref,rows):
                                checks.append(dict(prefill=tensor_equal(torch,a0,a1),
                                    all_kv=all(tensor_equal(torch,x,y) for x,y in zip(k0,k1)),
                                    continuation=tensor_equal(torch,d0,d1)))
                            t["exact_checks"]=checks
                            t["exact"]=len(checks)==2 and all(all(c.values()) for c in checks)
                        persist()
                        print("PREFILL",key,name,"first_ms",t["first_ms"],"warm_ms",t["median_ms"],
                              "exact",t.get("exact"),flush=True)
                    r["gate"]=timing_gate(r["reference_before"]["median_ms"],r["reference_after"]["median_ms"],
                                          r["cold_graph"]["median_ms"])
                    persist()
        q["exact"]=all(r["cold_graph"]["exact"] and r["reference_after"]["exact"] for r in q["results"].values())
        q["complete"]=True
    except Exception as e:
        q["error"]=repr(e)
        raise
    finally:
        persist()
        print("COLD PREFILL EXACT",q["exact"],flush=True)


def cold_deltas(snapshots,report,enabled):
    rows=measure_deltas(snapshots,report)
    by_case={(s["case"],s["phase"]):s["metrics"]["scheduler"]["kv"] for s in snapshots}
    for row in rows:
        a,b=(by_case[(row["case"],p)].get("cold_prefill_graphs") for p in ("after_warmup","after_measured"))
        if not enabled:
            if a is not None or b is not None:
                raise ValueError("Reference used cold graph")
            row["cold_prefill_replays"]=0
            continue
        validate_cold_stats(a)
        validate_cold_stats(b)
        counts={k:v-a["replays_by_key"].get(k,0) for k,v in b["replays_by_key"].items()}
        if any(v<0 for v in counts.values()):
            raise ValueError("Cold graph replay count decreased")
        row.update(cold_prefill_replays=sum(counts.values()),cold_prefill_tokens=b["rows"]-a["rows"],
                   cold_prefill_captures=b["captures"]-a["captures"],cold_prefill_by_key=counts)
        if row["cold_prefill_replays"]>row["fallbacks"]:
            raise ValueError("Cold graphs must be decode fallbacks")
    return rows


def serving(a,manifest,proof,plan,commit):
    a.output_dir.mkdir(parents=True)
    q=dict(complete=False,commit=commit,model=str(a.model_path),plan=plan,workload_sha256=digest(manifest),
           records=[],activation={},wave_metrics={})
    def persist(): save(a.output_dir/"summary.json",q)
    persist()
    save(a.output_dir/"workload.json",manifest)
    try:
        cmd=[sys.executable,"-u","-m","benchmarks.run_linux_cold_prefill_graph","--parity-only",
             "--model-path",str(a.model_path),"--baseline-dir",str(a.baseline_dir),
             "--serving-proof",str(a.serving_proof),"--output-dir",str(a.output_dir/"parity")]
        subprocess.check_call(cmd,cwd=ROOT)
        p=load(a.output_dir/"parity"/"summary.json")
        if (not p["complete"] or not p["exact"] or p["commit"]!=commit or p["plan"]!=json.loads(json.dumps(plan))
                or p["workload_sha256"]!=digest(manifest)):
            raise RuntimeError("Same-commit cold graph exactness failed")
        q["parity"]=dict(exact=True,gates={k:r["gate"] for k,r in p["results"].items()})
        persist()
        reports={}
        for name,enabled in PROFILES.items():
            folder=a.output_dir/name
            cmd=[sys.executable,"-u","-m","benchmarks.run_linux_cold_prefill_graph",
                 "--serve-profile",name,"--graph-plan",json.dumps(plan),
                 "--model-path",str(a.model_path),"--port",str(a.port)]
            rec=run_engine(name,a.model_path,a.port,folder,manifest,a.startup_timeout,launch_command=cmd,
                           checkpoint=checkpoint_writer(a.port,folder/"case_metrics.json"))
            q["records"].append(rec)
            r=reports[name]=load(folder/"report.json")
            validate_report(r,manifest)
            metrics=load(folder/"final_server_metrics.json")
            paired=verify_serving(name,metrics,selected="paired")
            kv=metrics["scheduler"]["kv"]
            g=kv["decode_graphs"]
            validate_activation(kv["w8a8_decode"],g,plan,required=BATCHES)
            w=kv["w8a8"]
            if (not tune_activation(w["tuned_gemm"],w["host_calls"],True,("head:1","head:32","gate_up:32"))
                    or metrics["idle_coalesce"]["configured_ms"]!=0):
                raise RuntimeError("Unexpected W8A8 base route")
            cold=kv.get("cold_prefill_graphs")
            if enabled:
                counts=validate_cold_stats(cold)
                if not counts:
                    raise RuntimeError("Candidate never replayed cold graph")
            elif cold is not None:
                raise RuntimeError("Reference unexpectedly replayed cold graph")
            lines=(folder/"server.log").read_text(errors="replace").splitlines()
            marker="[Isocline Infer] W8A8 calibration: "
            cal=[json.loads(s.split(marker,1)[1]) for s in lines if marker in s]
            if len(cal)!=1 or any(cal[0][k]!=proof["calibration"][k] for k in CAL_KEYS):
                raise RuntimeError("Calibration mismatch")
            q["activation"][name]=dict(native_widths=sorted(graph_widths(g)),paired=paired,cold=cold)
            q["wave_metrics"][name]=cold_deltas(load(folder/"case_metrics.json"),r,enabled)
            persist()
            time.sleep(a.cooldown_seconds)
        q["comparison"]=summarize(reports,q["records"],profiles=PROFILES)
        q["all_fixed_budget"]=all(r["fixed_budget_qualified"] for r in q["comparison"])
        q["complete"]=True
    except Exception as e:
        q["error"]=repr(e)
        raise
    finally:
        persist()
        print("COLD PREFILL SERVING COMPLETE",q["complete"],"FIXED BUDGET",q.get("all_fixed_budget"),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-path",type=Path,required=True)
    for name in ("baseline-dir","serving-proof","output-dir"):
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
        plan=parse_serving_plan(a.graph_plan)
        if set(plan)!=set(BATCHES):
            p.error("Require C1/C4 decode control")
        iso_serve(a.model_path,a.port,attention_overrides=settings(plan,PROFILES[a.serve_profile]),batch_budget=4096)
        return
    if (not a.baseline_dir or not a.serving_proof or not a.output_dir or a.output_dir.exists()
            or not 1<=a.port<=65535 or not math.isfinite(a.startup_timeout) or a.startup_timeout<=0
            or not math.isfinite(a.cooldown_seconds) or a.cooldown_seconds<0):
        p.error("Require baseline, adaptive serving proof and fresh output")
    a.model_path=a.model_path.resolve(strict=True)
    manifest,prior,_=baseline(a.baseline_dir,a.model_path)
    q=load(a.serving_proof/"summary.json")
    proof=load(a.serving_proof/"parity"/"summary.json")
    if (q["model"]!=str(a.model_path) or proof["model"]!=str(a.model_path) or q["commit"]!=proof["commit"]
            or q["workload_sha256"]!=digest(manifest) or proof["workload_sha256"]!=digest(manifest)
            or not proof["complete"] or not proof["quality_passed"]):
        p.error("Serving proof mismatch")
    commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    for sha in (q["commit"],q["source_commit"]):
        subprocess.check_call(["git","merge-base","--is-ancestor",sha,commit],cwd=ROOT)
    plan=extract_plan(q)
    if a.parity_only:
        parity(a,manifest,proof,prior,plan,commit)
    else:
        serving(a,manifest,proof,plan,commit)


if __name__=="__main__":
    main()
