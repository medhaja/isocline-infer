"""Same-history, next-token NLL and serving ablation of adaptive W8A8."""
import argparse
import gc
import math
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from benchmarks.benchmark_cross_engine import digest, save
from benchmarks.run_linux_attention_ablation import summarize
from benchmarks.run_linux_batch_numerics import select_trial, run_layout, quality_summary
from benchmarks.run_linux_fp16_comparison import ROOT, PORT, configure_linux_threading, iso_serve, run_engine
from benchmarks.run_linux_scheduler_budget import checkpoint_writer, measure_deltas
from benchmarks.run_sglang_comparison import baseline, load, validate_report

PROFILES = dict(reference_before="off", w8a8_head="head", w8a8_mlp="mlp",
                w8a8_combined="combined", reference_after="off")
SMOOTH_PROFILES = dict(reference_before="off", smooth_mlp="smooth_mlp",
                       smooth_combined="smooth_combined", reference_after="off")
ALL_PROFILES={**PROFILES,**SMOOTH_PROFILES}


def overrides(name):
    return dict(ISOCLINE_INFER_NATIVE_PAGED_ATTENTION="0",
                ISOCLINE_INFER_PREFILL_ATTENTION="reference",
                ISOCLINE_INFER_PACKED_BATCH_METADATA="1",
                ISOCLINE_INFER_FUSED_GRAPH_METADATA="0",
                ISOCLINE_INFER_PACKED_QKV="0",
                ISOCLINE_INFER_BATCH_PREFILL="off",
                ISOCLINE_INFER_W8A8_MODE=ALL_PROFILES[name])


def command(name,model,port):
    return [sys.executable,"-u","-m","benchmarks.run_linux_w8a8_ablation",
            "--serve-profile",name,"--model-path",str(model),"--port",str(port)]


def active(mode,counts):
    expected={"off":set(),"head":{"head_calls"},"mlp":{"gate_up_calls","down_calls"},
              "combined":{"head_calls","gate_up_calls","down_calls"}}[mode.removeprefix("smooth_")]
    return {k for k,v in counts.items() if v>0}==expected


def numerical_gate(report,mode,counts,nll):
    # An exploratory quantized-model threshold, NOT bitwise or task quality.
    return (active(mode,counts) and report["max_relative_rmse"]<=0.15
            and report["min_cosine"]>=0.99
            and report["top1_mismatches"]<=0.15*report["checkpoints"]
            and all(math.isfinite(v["delta_nll"]) and v["delta_nll"]<=0.1
                    for v in nll.values()))


def verify_activation(name,metrics):
    s=metrics["scheduler"]
    b=s["kv"].get("packed_batch_metadata")
    if not b or b["builds"]!=s["iterations"] or b["int64_values"]<=0:
        raise ValueError("Packed metadata must be active on all profiles")
    g=s["kv"]["decode_graphs"]
    if g["fused_metadata_enabled"] or g["fused_metadata_updates"]:
        raise ValueError("Unexpected fused metadata")
    state=s["kv"].get("w8a8",{})
    mode=ALL_PROFILES[name]
    if state.get("mode","off")!=mode or not active(mode,state.get("host_calls",{})):
        raise ValueError("W8A8 activation failed: "+repr(state))
    return dict(w8a8=state,packed_metadata=b,decode_graphs=g)


def nll_eval(torch,model,sequences):
    """Actual next-token labels, not previous candidate-generated outputs.

    Batch equal-length prompts (up to four) to exercise large MLP shapes.
    Project at most 32 logit rows per call to exercise the head policy and
    bound the temporary full-vocabulary memory.
    """
    from collections import defaultdict
    import torch.nn.functional as F
    buckets=defaultdict(list)
    for seq in sequences:
        if len(seq)>1: buckets[len(seq)].append(seq)
    total=0.0
    tokens=0
    with torch.inference_mode():
        for length,seqs in buckets.items():
            for i in range(0,len(seqs),4):
                x=torch.tensor(seqs[i:i+4],device="cuda",dtype=torch.long)
                h=model.model(x)[:,:-1,:].reshape(-1,model.config.hidden_size).contiguous()
                labels=x[:,1:].reshape(-1)
                for lo in range(0,labels.numel(),32):
                    pred=model.lm_head(h[lo:lo+32]).float()
                    loss=F.cross_entropy(pred,labels[lo:lo+32],reduction="sum")
                    total+=float(loss.item())
                tokens+=labels.numel()
    if tokens<=0 or not math.isfinite(total):
        raise ValueError("Invalid next-token NLL")
    return dict(tokens=tokens,nll=total/tokens)


def parity(model,manifest,prior,out,commit,smooth=False):
    from run_isocline_infer_v2 import plan,clean_environment
    settings=plan("small-fp16",model_path=model)["environment"]
    settings.update(overrides("reference_before"))
    env=clean_environment(os.environ,settings)
    os.environ.clear()
    os.environ.update(env)
    import torch
    from importlib.metadata import version
    from isocline_infer.models.tokenizer import Tokenizer
    from isocline_infer.models.weight_loader import load_model
    from isocline_infer.kernels.preload import preload_cuda_extensions
    from isocline_infer.models.w8a8_model import enable_w8a8,reset_stats,stats
    from benchmarks.check_mixed_precision import HOLDOUT
    from benchmarks.check_calibrated_int4 import FRESH_EVAL
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    runtime=dict(torch=str(torch.__version__),cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0),
                 capability=list(torch.cuda.get_device_capability(0)),transformers=version("transformers"))
    if any(runtime[k]!=prior[k] for k in runtime):
        raise ValueError("Use original baseline environment")
    trial=select_trial(manifest,1)
    tok=Tokenizer(model)
    prompts=[list(tok.encode_chat(q["messages"])) for q in trial["requests"]]
    if any(len(ids)!=trial["prompt_tokens"] for ids in prompts):
        raise ValueError("Prompt tokenizer parity failed")
    prose=list(tok.encode("\n".join(HOLDOUT+FRESH_EVAL)))
    # Natural-text smoke blocks plus the entire original prompt workload.
    held=[prose[i:i+128] for i in range(0,len(prose),128) if len(prose[i:i+128])>1]
    sets=dict(workload=prompts,prose_smoke=held)
    out.mkdir(parents=True)
    meta=dict(schema=1,model=str(model),runtime=runtime,commit=commit,workload_sha256=digest(manifest),
              prompt_ids_sha256=digest(prompts),prose_ids_sha256=digest(held),case=trial["id"],
              complete=False,results={},smooth=smooth,scope="fixed C32 teacher history and small actual-token NLL; not general quality")
    try:
        m=load_model(model,weight_quantization="fp16").eval()
        preload_cuda_extensions()
        reset_stats()
        teacher,ref,graph=run_layout(torch,m,prompts,trial["cap"],32,32)
        reference_nll={name:nll_eval(torch,m,seqs) for name,seqs in sets.items()}
        meta["reference_nll"]=reference_nll
        meta["reference_graph"]=graph
        save(out/"teacher_tokens.json",teacher)
        del m
        gc.collect()
        torch.cuda.empty_cache()
        candidates=SMOOTH_PROFILES if smooth else PROFILES
        for name,mode in candidates.items():
            if mode=="off": continue
            m=load_model(model,weight_quantization="fp16").eval()
            if smooth:
                from isocline_infer.models.w8a8_smoothing import enable_smoothed_w8a8
                added=enable_smoothed_w8a8(m,model,mode)
            else:
                added=enable_w8a8(m,mode)
            reset_stats()
            rows,g=run_layout(torch,m,prompts,trial["cap"],32,32,teacher=teacher,reference=ref)
            counts=stats()
            report=quality_summary(rows,len(prompts)*trial["cap"])
            nll={}
            for key,seqs in sets.items():
                actual=nll_eval(torch,m,seqs)
                r=reference_nll[key]
                if actual["tokens"]!=r["tokens"]: raise ValueError("NLL token mismatch")
                nll[key]=dict(tokens=actual["tokens"],reference=r["nll"],candidate=actual["nll"],
                              delta_nll=actual["nll"]-r["nll"])
            report.update(activation=counts,graph=g,nll=nll,additional_weight_bytes=added,
                          numerical_gate=numerical_gate(report,mode,counts,nll))
            if smooth:
                report["calibration"]=m.w8a8_calibration
            meta["results"][name]=report
            save(out/(name+".json"),rows)
            save(out/"summary.json",meta)
            print(json.dumps({k:v for k,v in report.items() if k not in ("graph","mismatch_rows")}),flush=True)
            del m
            gc.collect()
            torch.cuda.empty_cache()
        meta["complete"]=True
    except Exception as exc:
        meta["error"]=repr(exc)
        raise
    finally:
        save(out/"summary.json",meta)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-path",type=Path,required=True)
    p.add_argument("--baseline-dir",type=Path)
    p.add_argument("--output-dir",type=Path)
    p.add_argument("--numerics",action="store_true")
    p.add_argument("--smooth",action="store_true",help="Select activation-smoothed MLP/combined experiment")
    p.add_argument("--parity-dir",type=Path)
    p.add_argument("--startup-timeout",type=float,default=1200)
    p.add_argument("--cooldown-seconds",type=float,default=15)
    p.add_argument("--port",type=int,default=PORT)
    p.add_argument("--serve-profile",choices=ALL_PROFILES,help=argparse.SUPPRESS)
    a=p.parse_args()
    if sys.platform!="linux":
        p.error("Linux only")
    configure_linux_threading()
    if a.serve_profile:
        iso_serve(a.model_path,a.port,attention_overrides=overrides(a.serve_profile),batch_budget=4096)
        return
    if a.baseline_dir is None or a.output_dir is None or a.output_dir.exists() or not (
            1<=a.port<=65535 and a.startup_timeout>0 and a.cooldown_seconds>=0):
        p.error("Use original baseline, fresh output and valid timeouts")
    model=a.model_path.resolve(strict=True)
    manifest,prior,_=baseline(a.baseline_dir,model)
    commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    if a.numerics:
        parity(model,manifest,prior,a.output_dir,commit,a.smooth)
        return
    if a.parity_dir is None:
        p.error("Pass --parity-dir from same-commit numerical run")
    q=load(a.parity_dir/"summary.json")
    if not q["complete"] or q["commit"]!=commit or q["workload_sha256"]!=digest(manifest) or q.get("smooth",False)!=a.smooth:
        p.error("Use matching complete numerical run")
    candidate_profiles=SMOOTH_PROFILES if a.smooth else PROFILES
    profiles={n:mode for n,mode in candidate_profiles.items()
              if mode=="off" or q["results"][n]["numerical_gate"]}
    if len(profiles)==2:
        p.error("Neither candidate passed the exploratory numerical gate")
    probe=json.loads(subprocess.check_output([sys.executable,"-c",
        "import json,torch; from importlib.metadata import version; "
        "print(json.dumps(dict(torch=str(torch.__version__),cuda=torch.version.cuda,"
        "gpu=torch.cuda.get_device_name(0),capability=torch.cuda.get_device_capability(0),"
        "transformers=version('transformers'))))"],text=True,timeout=120))
    if any(probe[k]!=prior[k] for k in probe) or probe!=q["runtime"]:
        p.error("Use original baseline environment")
    a.output_dir.mkdir(parents=True)
    save(a.output_dir/"workload.json",manifest)
    meta=dict(schema=1,model=str(model),runtime=probe,workload_sha256=digest(manifest),
              commit=commit,profiles=profiles,excluded_profiles=list(set(candidate_profiles)-set(profiles)),smooth=a.smooth,
              batch_budget=4096,records=[],activation={},wave_metrics={},complete=False)
    reports={}
    try:
        for name in profiles:
            folder=a.output_dir/name
            record=run_engine(name,model,a.port,folder,manifest,a.startup_timeout,
                              launch_command=command(name,model,a.port),
                              checkpoint=checkpoint_writer(a.port,folder/"case_metrics.json"))
            report=load(folder/"report.json")
            validate_report(report,manifest)
            meta["records"].append(record)
            reports[name]=report
            meta["activation"][name]=verify_activation(name,load(folder/"final_server_metrics.json"))
            if profiles[name].startswith("smooth_"):
                marker="[Isocline Infer] W8A8 calibration: "
                log=(folder/"server.log").read_text(errors="replace")
                records=[json.loads(line.split(marker,1)[1]) for line in log.splitlines() if marker in line]
                expected=q["results"][name]["calibration"]
                if len(records)!=1 or any(records[0][k]!=expected[k]
                        for k in ("calibration_sha256","alpha","projections","tokens")):
                    raise ValueError("Serving calibration does not match numerical run")
                meta["activation"][name]["calibration"]=records[0]
            meta["wave_metrics"][name]=measure_deltas(load(folder/"case_metrics.json"),report)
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
