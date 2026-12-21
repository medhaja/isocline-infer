"""Qualify repeat-proven G32 MLP kernels on all 24 layers, not HTTP serving."""
import argparse
import gc
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

from benchmarks.benchmark_cross_engine import digest,save
from benchmarks.run_linux_batch_numerics import run_layout,select_trial,quality_summary
from benchmarks.run_linux_fp16_comparison import ROOT,configure_linux_threading
from benchmarks.run_linux_fused_w8a8_ablation import runtime_probe,activation as regular_activation
from benchmarks.run_linux_paired_decode_ablation import overrides,activated,logit_gate,nll_gate,WIDTHS
from benchmarks.run_linux_idle_coalesce import qualified_proof
from benchmarks.run_linux_native_w4a8_model import matches,candidate_nll,CAL_KEYS
from benchmarks.run_linux_value_attention import heldout_windows
from benchmarks.run_paired_kv_gather import paired_summary
from benchmarks.profile_linux_smooth_w8a8 import load_profile_model
from benchmarks.run_sglang_comparison import baseline,load
from isocline_infer.models.w4a8_mlp_policy import GATE,DOWN,GEOMETRY,MODES,expected_calls


def measured(q,kind,m):
    split=kind=="down"
    variant=(DOWN if split else GATE).get(m)
    if variant is None:
        return False
    r=q.get("results",{}).get(f"{kind}:{m}:g32",{})
    if (r.get("kind")!=kind or r.get("M")!=m or r.get("group_size")!=32
            or (r.get("K"),r.get("N"))!=GEOMETRY[kind] or len(r.get("sweeps",[]))!=2):
        return False
    e,w,n,s=variant
    name=f"{e}_w{w}_m{n}_s{s}" if split else f"{e}_w{w}_n{n}_m{s}"
    controls=("fp16","seq") if split else ("fp16","ref") if m==4 else ("fp16","ref","w8")
    try:
        for sweep in r["sweeps"]:
            row=sweep["candidates"][name]
            if row.get("status")!="ok" or tuple(row["variant"])!=variant:
                return False
            if split:
                if row["exact_partition_oracle"]!=[True,True] or row["reassociation_passed"] is not True:
                    return False
            elif row["kernel_exact"] is not True or row["exact_full_panels"]!=[True,True] or row["exact_oracle_panels"]!=[True,True]:
                return False
            for c in controls:
                cmp=paired_summary(sweep[c+"_before"],sweep[c+"_after"],row["timing"])
                if not cmp["stable"] or not math.isfinite(cmp["speedup"]) or cmp["speedup"]<=1.05:
                    return False
    except (KeyError,TypeError,ValueError,ZeroDivisionError):
        return False
    return True


def check_calls(state,mode,b):
    expected=expected_calls(mode,b)
    layers=state.get("layers",{})
    return (state.get("mode")==mode and set(layers)=={str(i) for i in range(24)}
            and all(set(c)==expected and all(type(v) is int and v>0 for v in c.values())
                    for c in layers.values()))


def quality(report,mode,b):
    if not expected_calls(mode,b):
        return logit_gate(report,"paired")
    return (report["checkpoints"]==1024 and report["max_relative_rmse"]<=.15
            and report["min_cosine"]>=.99 and report["top1_mismatches"]<=.15*1024)


def timing_gate(before,after,got):
    if not all(math.isfinite(x) and x>0 for x in (before,after,got)):
        raise ValueError("Invalid timing")
    drift=abs(before-after)/before
    speedup=min(before,after)/got
    return dict(reference_drift=drift,min_speedup=speedup,passed=drift<=.05 and speedup>1.02)


def release(ex,states):
    if not ex.failed:
        for s in states:
            if not s.closed:
                ex.release_request(s)
        ex.clear_prefix_cache()
        ex.cache.allocator.check_invariants()
        if ex.cache.allocator.num_free!=ex.cache.num_blocks:
            raise RuntimeError("Leaked KV blocks")


def nll(torch,model,prompts,b):
    from isocline_infer.engine.batch import BatchItem
    from isocline_infer.engine.batch_executor import BatchedModelExecutor
    from torch.nn.functional import cross_entropy
    if len(prompts)!=32 or b not in WIDTHS or any(len(p)<160 for p in prompts):
        raise ValueError("Invalid NLL geometry")
    ex=BatchedModelExecutor(model,num_blocks=1024,block_size=16)
    states=[]
    loss=0.
    tokens=0
    try:
        for lo in range(0,32,b):
            group=[ex.create_request(f"nll-{i}") for i in range(lo,lo+b)]
            states.extend(group)
            rows=prompts[lo:lo+b]
            ex.execute_batch([BatchItem(s,p[:128]) for s,p in zip(group,rows)],greedy=False)
            for step in range(128,159):
                logits=ex.execute_batch([BatchItem(s,[p[step]]) for s,p in zip(group,rows)],greedy=False)
                labels=torch.tensor([p[step+1] for p in rows],device=logits.device,dtype=torch.long)
                if logits.shape!=(b,model.config.vocab_size) or not torch.isfinite(logits).all().item():
                    raise RuntimeError("Invalid NLL logits")
                loss+=cross_entropy(logits.float(),labels,reduction="sum").item()
                tokens+=b
            if any(s.length!=159 for s in group):
                raise RuntimeError("Wrong NLL context length")
            release(ex,group)
        graph=ex.decode_graphs.stats()
        if graph["replays"]!=31*32//b or graph["greedy_replays"]:
            raise RuntimeError("Wrong NLL graph replay count")
        return dict(tokens=tokens,nll=loss/tokens,graph=graph)
    finally:
        release(ex,states)
        del ex
        gc.collect()
        torch.cuda.empty_cache()


def timings(torch,model,prompts,teacher,b):
    from isocline_infer.engine.batch import BatchItem
    from isocline_infer.engine.batch_executor import BatchedModelExecutor
    ex=BatchedModelExecutor(model,num_blocks=1024,block_size=16)
    def wave(w):
        states=[]
        elapsed=[]
        before=ex.decode_graphs.stats()
        try:
            for i in range(b):
                states.append(ex.create_request(f"timing-{w}-{i}"))
            for step in range(32):
                items=[BatchItem(s,prompts[i] if step==0 else [teacher[step-1][i]]) for i,s in enumerate(states)]
                torch.cuda.synchronize()
                start=time.perf_counter()
                ids=ex.execute_batch(items,greedy=True)
                torch.cuda.synchronize()
                elapsed.append((time.perf_counter()-start)*1000)
                if ids.shape!=(b,) or ids.dtype!=torch.long:
                    raise RuntimeError("Wrong greedy output geometry")
            after=ex.decode_graphs.stats()
            if (after["greedy_replays"]-before["greedy_replays"]!=31
                    or after["replays"]-before["replays"]!=31
                    or any(s.length!=159 for s in states)):
                raise RuntimeError("Wrong timing graph geometry")
            return dict(prefill_ms=elapsed[0],decode_step_ms=elapsed[1:],
                        decode_median_ms=statistics.median(elapsed[1:]),
                        captures=after["captures"]-before["captures"])
        finally:
            release(ex,states)
    try:
        warm=wave(0)
        waves=[wave(i) for i in range(1,4)]
        if any(w["captures"] for w in waves):
            raise RuntimeError("Measured wave captured a new graph")
        ms=statistics.median(w["decode_median_ms"] for w in waves)
        return dict(warmup=warm,waves=waves,median_decode_step_ms=ms,
                    median_step_tokens_per_second=b*1000/ms)
    finally:
        del ex
        gc.collect()
        torch.cuda.empty_cache()


def run(a,manifest,prior,proof,tuned,gate,split,commit):
    from run_isocline_infer_v2 import plan,clean_environment
    from isocline_infer.models.w8a8_policy import TUNED_GEMM_FLAG
    settings=plan("small-fp16",model_path=a.model_path)["environment"]
    settings.update(overrides("paired"),**{TUNED_GEMM_FLAG:"1","ISOCLINE_INFER_IDLE_COALESCE_MS":"0"})
    env=clean_environment(os.environ,settings)
    os.environ.clear()
    os.environ.update(env)
    import torch
    from isocline_infer.models.tokenizer import Tokenizer
    from isocline_infer.models.weight_loader import load_model
    from isocline_infer.kernels.preload import preload_cuda_extensions
    from isocline_infer.models.experimental_decode import reset_stats as reset_paired,stats as paired_stats
    from isocline_infer.models.w8a8_model import reset_stats as reset_w8,stats as w8_stats,tuned_stats
    from isocline_infer.models.w4a8_mlp_model import collect,prepare,activate,stats
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    runtime=runtime_probe()
    if runtime!=proof["runtime"] or any(runtime[k]!=prior[k] for k in runtime):
        raise ValueError("Runtime mismatch")
    tok=Tokenizer(a.model_path)
    prompts=[list(tok.encode_chat(q["messages"])) for q in select_trial(manifest,1)["requests"]]
    if any(len(p)!=128 for p in prompts) or digest(prompts)!=proof["prompt_ids_sha256"]:
        raise ValueError("Prompt mismatch")
    heldout=heldout_windows(tok)
    a.output_dir.mkdir(parents=True)
    meta=dict(schema=1,complete=False,model=str(a.model_path),runtime=runtime,commit=commit,
              scope="fixed history, heldout actual-token NLL and warm executor; not serving TPS",
              workload_sha256=digest(manifest),prompt_ids_sha256=digest(prompts),
              heldout_sha256=digest(heldout),calibration=proof["calibration"],
              source_commits={k:v["commit"] for k,v in (("paired",proof),("tuned",tuned),("gate",gate),("split",split))},
              dispatch=dict(gate=GATE,down=DOWN),results={},nll={},timings={},qualified={})
    def persist(): save(a.output_dir/"summary.json",meta)
    persist()
    model=None
    try:
        model=load_profile_model(torch,load_model,a.model_path)
        if any(model.w8a8_calibration[k]!=proof["calibration"][k] for k in CAL_KEYS):
            raise ValueError("Calibration mismatch")
        preload_cuda_extensions()
        keys=set(model.state_dict())
        before=torch.cuda.memory_allocated()
        moments,calibration=collect(model,a.model_path)
        errors,added=prepare(model,moments)
        del moments
        gc.collect()
        torch.cuda.empty_cache()
        if set(model.state_dict())!=keys:
            raise RuntimeError("Checkpoint keys changed")
        meta.update(mlp_calibration=calibration,reconstruction=errors,additional_bytes=added,
                    allocated_delta=torch.cuda.memory_allocated()-before)
        persist()
        def choose(mode):
            activate(model,mode)
            reset_paired()
            reset_w8()
        def check(mode,b):
            s,p,w,t=stats(model),paired_stats(),w8_stats(),tuned_stats()
            if not check_calls(s,mode,b) or not activated(p,"paired",(f"{b}x256",)) or not regular_activation(w,False) or not t["enabled"]:
                raise RuntimeError(f"Backend mismatch: {s}, {p}, {w}, {t}")
            return dict(native=s,paired=p,w8=w,tuned=t)
        for b in WIDTHS:
            key=str(b)
            print("=== C",b,"===",flush=True)
            meta["results"][key]={}
            choose("off")
            with torch.inference_mode():
                teacher,ref,g0=run_layout(torch,model,prompts,32,b,b)
            a0=check("off",b)
            # Inactive shapes are tested once through both mode to establish fallback equality.
            modes=("both",) if b==1 else ("gate","down","both") if b in (4,16) else ("down","both")
            for mode in modes:
                choose(mode)
                with torch.inference_mode():
                    rows,g1=run_layout(torch,model,prompts,32,b,b,teacher=teacher,reference=ref)
                r=quality_summary(rows,1024)
                r.update(passed=quality(r,mode,b),reference_activation=a0,
                         candidate_activation=check(mode,b),reference_graph=g0,candidate_graph=g1)
                meta["results"][key][mode]=r
                save(a.output_dir/f"{mode}_c{b}_rows.json",rows)
                persist()
                print("QUALITY",b,mode,r["passed"],r["top1_mismatches"],r["max_relative_rmse"],r["min_cosine"],flush=True)
                del rows
            del ref
            gc.collect()
            candidates=[m for m,r in meta["results"][key].items() if r["passed"] and expected_calls(m,b)]
            # C32 down/both dispatch identically: avoid duplicate NLL/timing.
            if b==32 and "down" in candidates and "both" in candidates:
                candidates.remove("both")
            meta["nll"][key]={}
            meta["timings"][key]={}
            meta["qualified"][key]=[]
            if not candidates:
                persist()
                continue
            for mode in ("off",*candidates):
                choose(mode)
                with torch.inference_mode():
                    r=nll(torch,model,heldout,b)
                r["activation"]=check(mode,b)
                if mode!="off":
                    r["delta_nll"]=r["nll"]-meta["nll"][key]["off"]["nll"]
                    r["passed"]=candidate_nll(meta["nll"][key]["off"],r)
                meta["nll"][key][mode]=r
                persist()
                print("NLL",b,mode,r["nll"],r.get("delta_nll"),flush=True)
            candidates=[m for m in candidates if meta["nll"][key][m]["passed"]]
            if not candidates:
                continue
            for label,mode in (("reference_before","off"),*((m,m) for m in candidates),("reference_after","off")):
                choose(mode)
                with torch.inference_mode():
                    r=timings(torch,model,prompts,teacher,b)
                # Shorter prefill at smaller widths can still exercise all W8 branches.
                r["activation"]=check(mode,b)
                meta["timings"][key][label]=r
                persist()
                print("TIMING",b,label,r["median_decode_step_ms"],flush=True)
            t=meta["timings"][key]
            for mode in candidates:
                t[mode]["gate"]=timing_gate(t["reference_before"]["median_decode_step_ms"],
                    t["reference_after"]["median_decode_step_ms"],t[mode]["median_decode_step_ms"])
                if t[mode]["gate"]["passed"]:
                    meta["qualified"][key].append(mode)
            persist()
        meta["complete"]=True
    except Exception as e:
        meta["error"]=repr(e)
        raise
    finally:
        if model is not None and hasattr(model,"w4a8_mlp_mode"):
            activate(model,"off")
        persist()
        print("G32 MLP QUALIFIED",meta["qualified"],flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("model-path","baseline-dir","paired-proof","tuned-proof","gate-proof","split-proof","output-dir"):
        p.add_argument("--"+name,type=Path,required=True)
    a=p.parse_args()
    if sys.platform!="linux" or a.output_dir.exists():
        p.error("Linux and fresh output directory required")
    configure_linux_threading()
    a.model_path=a.model_path.resolve(strict=True)
    manifest,prior,_=baseline(a.baseline_dir,a.model_path)
    proof,tuned,gate,split=[load(folder/"summary.json") for folder in (
        a.paired_proof,a.tuned_proof,a.gate_proof,a.split_proof)]
    if (not qualified_proof(proof,manifest,a.model_path) or not tuned.get("complete")
            or not tuned.get("qualified") or tuned.get("model")!=str(a.model_path)
            or tuned.get("workload_sha256")!=digest(manifest) or tuned.get("runtime")!=proof["runtime"]
            or set(tuned.get("results",{}))!={str(b) for b in WIDTHS}
            or not all(logit_gate(r,"paired") for r in tuned["results"].values())
            or not nll_gate(tuned["nll"]["reference"],tuned["nll"]["tuned"],"paired")
            or not all(matches(q,proof,manifest,a.model_path) and q.get("layer")==12 for q in (gate,split))
            or not all(measured(gate,"gate_up",m) for m in GATE)
            or not all(measured(split,"down",m) for m in DOWN)):
        p.error("Require matching repeat-qualified G32 MLP evidence and reference")
    commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    for q in (proof,tuned,gate,split):
        subprocess.check_call(["git","merge-base","--is-ancestor",q["commit"],commit],cwd=ROOT)
    run(a,manifest,prior,proof,tuned,gate,split,commit)


if __name__=="__main__":
    main()
