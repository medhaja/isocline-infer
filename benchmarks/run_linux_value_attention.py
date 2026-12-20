"""Qualify direct Tensor Core AV only, with exact paired QK/softmax.

Compare fixed teacher histories and genuine next-token labels at width 256;
only proceed to bracketed HTTP serving if the established quality gate passes.
"""
import argparse
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from benchmarks.benchmark_cross_engine import digest, save
from benchmarks.run_linux_attention_ablation import summarize
from benchmarks.run_linux_batch_numerics import select_trial,run_layout,quality_summary
from benchmarks.run_linux_fp16_comparison import ROOT,PORT,configure_linux_threading,iso_serve,run_engine
from benchmarks.run_linux_scheduler_budget import checkpoint_writer,measure_deltas
from benchmarks.run_linux_fused_w8a8_ablation import runtime_probe,activation as w8a8_activation
from benchmarks.run_linux_paired_decode_ablation import (
    overrides as paired_overrides,activated,logit_gate,nll_gate,actual_decode_nll,
    phase_timings,verify_serving,WIDTHS,
)
from benchmarks.run_linux_idle_coalesce import qualified_proof
from benchmarks.profile_linux_smooth_w8a8 import load_profile_model
from benchmarks.run_sglang_comparison import baseline,load,validate_report
from isocline_infer.models.experimental_decode import FLAG,VALUE_SHAPES

PROFILES=dict(reference_before="paired",value="value",reference_after="paired")
# Original coherent prose, not benchmark prompts or generated teacher outputs.
# Overlapping windows are a numerical smoke test, not a representative corpus.
PASSAGES=(
    """A coastal weather station records the temperature, pressure, wind direction and rainfall every hour. Its instruments are mounted away from buildings so that the measurements are not distorted by warm walls or turbulent air. During the rainy season the staff inspect the station more frequently because leaves and small branches can obstruct the rain gauge. One morning the observer notices that the pressure reading has declined steadily since midnight, while the wind has shifted from the northeast to the south. She compares the new measurements with the previous afternoon's observations and checks that the clock on the recording device still agrees with the reference clock. A separate sensor confirms the decline in pressure. The observer prepares a report describing the changes without claiming that one measurement alone can predict the arrival of a storm. A neighboring station sends its own readings over a radio link, and the two sets of observations help identify the movement of the weather system. After recording the latest data, the observer cleans the enclosure and replaces a battery that has begun to lose its charge. The records are archived for later analysis, including the times of maintenance visits. Scientists who study the region use those records to compare seasonal patterns across several decades, but they must account for changes in instruments and station location before drawing conclusions about long term trends.""",
    """A small public library is preparing to move its collection into a renovated building. The librarians begin by inspecting each shelf and recording books whose labels have become difficult to read. They assign each crate a number and write its contents in a shared register before placing any books inside. A volunteer discovers that two editions of a local history book have almost identical covers, but different publication dates and page counts. Rather than change the catalogue immediately, he asks a librarian to compare the title pages with the existing records. Meanwhile, another team checks the new shelving against the floor plan and ensures that the aisles remain accessible. They place frequently borrowed books near the entrance and reserve the quieter rooms for readers who need space to study. A delivery truck arrives in the afternoon, and the team loads the crates in the order in which they will be needed at the new building. At the destination each crate is checked against the register before it is opened. The staff discover several missing bookmarks and a damaged box but find that all the books have arrived. Once the shelves are filled, they verify the catalogue by locating a sample of books from different sections. They also leave some space on each shelf for new acquisitions. The library opens the following week with a temporary information desk to help visitors become familiar with the layout."""
)


def overrides(profile):
    return dict(paired_overrides("paired"), **{FLAG:PROFILES[profile],
                 "ISOCLINE_INFER_IDLE_COALESCE_MS":"0"})


def value_activation(state, selected, required=()):
    if not activated(state,selected,required):
        return False
    if selected!="value":
        return not state.get("value_calls_by_shape")
    counts=state.get("value_calls_by_shape")
    if not isinstance(counts,dict):
        return False
    total=state["calls_by_shape"]
    allowed={f"{b}x{w}" for b,w in VALUE_SHAPES}
    return (set(counts)==set(total)&allowed
            and all(type(v) is int and v>0 and v==total[k] for k,v in counts.items())
            and all(k in counts for k in required if k in allowed))


def heldout_windows(tokenizer):
    result=[]
    for passage in PASSAGES:
        ids=list(tokenizer.encode(passage))
        if len(ids)<175:
            raise ValueError("Need 16 distinct real-token windows per passage")
        for i in range(16):
            start=i*(len(ids)-160)//15
            result.append(ids[start:start+160])
    if len(result)!=32 or len({tuple(x) for x in result})!=32:
        raise ValueError("Unexpected real-token window geometry")
    return result


def quality_gate(r,b):
    if b not in WIDTHS:
        return False
    # Previously established direct-GQA limits, not relaxed. Nonactive paths
    # must remain exactly equal to paired attention.
    return logit_gate(r,"direct" if (b,256) in VALUE_SHAPES else "paired")


def parity(model_path,manifest,prior,out,commit,proof):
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
    if runtime!=proof["runtime"] or any(runtime[k]!=prior[k] for k in runtime):
        raise ValueError("Runtime mismatch")
    tok=Tokenizer(model_path)
    prompts=[list(tok.encode_chat(q["messages"])) for q in select_trial(manifest,1)["requests"]]
    if any(len(x)!=128 for x in prompts) or digest(prompts)!=proof["prompt_ids_sha256"]:
        raise ValueError("Prompt mismatch")
    heldout=heldout_windows(tok)
    out.mkdir(parents=True)
    meta=dict(schema=1,model=str(model_path),runtime=runtime,commit=commit,
              workload_sha256=digest(manifest),prompt_ids_sha256=digest(prompts),
              heldout_sha256=digest(heldout),heldout_scope="32 overlapping 160-token windows, two original prose passages, 992 scored next tokens at width 256",
              complete=False,qualified=False,results={},nll={},phase_timings={})
    save(out/"summary.json",meta)
    def activate(selected):
        os.environ[FLAG]=selected
        reset_stats()
        reset_w8a8()
    def check(selected,required):
        state=stats()
        if not value_activation(state,selected,required) or not w8a8_activation(w8a8_stats(),False):
            raise RuntimeError(f"Wrong backend {state}")
        return state
    try:
        model=load_profile_model(torch,load_model,model_path)
        if model.w8a8_mode!="smooth_combined" or any(l.mlp.w8a8_gate_up.fused for l in model.model.layers):
            raise ValueError("Expected unfused smooth W8A8")
        actual=model.w8a8_calibration
        if any(actual[k]!=proof["calibration"][k] for k in ("calibration_sha256","alpha","projections","tokens")):
            raise ValueError("Calibration mismatch")
        meta["calibration"]=actual
        preload_cuda_extensions()
        for b in WIDTHS:
            print(f"=== FIXED-HISTORY C{b} ===",flush=True)
            activate("paired")
            with torch.inference_mode():
                teacher,ref,g0=run_layout(torch,model,prompts,32,b,b)
            check("paired",(f"{b}x256",))
            activate("value")
            with torch.inference_mode():
                rows,g1=run_layout(torch,model,prompts,32,b,b,teacher=teacher,reference=ref)
            result=quality_summary(rows,1024)
            result.update(logit_gate=quality_gate(result,b),activation=check("value",(f"{b}x256",)),
                          reference_graph=g0,candidate_graph=g1)
            meta["results"][str(b)]=result
            save(out/f"rows_c{b}.json",rows)
            save(out/"summary.json",meta)
            print(json.dumps({k:v for k,v in result.items() if k!="mismatch_rows"}),flush=True)
            del ref,rows
            gc.collect()
        for selected in ("paired","value"):
            activate(selected)
            with torch.inference_mode():
                r=actual_decode_nll(torch,model,heldout,prefix=128)
            r["activation"]=check(selected,("32x256",))
            meta["nll"][selected]=r
            save(out/"summary.json",meta)
            print("ACTUAL NLL",selected,json.dumps(r),flush=True)
        meta["qualified"]=(all(r["logit_gate"] for r in meta["results"].values())
                           and nll_gate(meta["nll"]["paired"],meta["nll"]["value"],"direct"))
        if meta["qualified"]:
            for profile,selected in PROFILES.items():
                activate(selected)
                with torch.inference_mode():
                    r=phase_timings(torch,model,prompts,teacher)
                r["activation"]=check(selected,("32x256",))
                meta["phase_timings"][profile]=r
                save(out/"summary.json",meta)
        meta["complete"]=True
    except Exception as exc:
        meta["error"]=repr(exc)
        raise
    finally:
        os.environ[FLAG]="off"
        save(out/"summary.json",meta)
        print("VALUE QUALITY QUALIFIED",meta["qualified"],flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-path",type=Path,required=True)
    p.add_argument("--baseline-dir",type=Path)
    p.add_argument("--paired-proof",type=Path)
    p.add_argument("--output-dir",type=Path)
    p.add_argument("--numerics",action="store_true")
    p.add_argument("--parity-dir",type=Path)
    p.add_argument("--port",type=int,default=PORT)
    p.add_argument("--startup-timeout",type=float,default=1200)
    p.add_argument("--cooldown-seconds",type=float,default=20)
    p.add_argument("--serve-profile",choices=PROFILES,help=argparse.SUPPRESS)
    a=p.parse_args()
    if sys.platform!="linux": p.error("Linux only")
    configure_linux_threading()
    if a.serve_profile:
        iso_serve(a.model_path,a.port,attention_overrides=overrides(a.serve_profile),batch_budget=4096)
        return
    if (a.baseline_dir is None or a.paired_proof is None or a.output_dir is None or a.output_dir.exists()
            or not 1<=a.port<=65535 or a.startup_timeout<=0 or a.cooldown_seconds<0):
        p.error("Require baseline, paired proof and fresh output")
    model=a.model_path.resolve(strict=True)
    manifest,prior,_=baseline(a.baseline_dir,model)
    proof=load(a.paired_proof/"summary.json")
    if not qualified_proof(proof,manifest,model): p.error("Require historical paired quality proof")
    commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    subprocess.check_call(["git","merge-base","--is-ancestor",proof["commit"],commit],cwd=ROOT)
    if a.numerics:
        parity(model,manifest,prior,a.output_dir,commit,proof)
        return
    if a.parity_dir is None: p.error("Require same-commit value numerics")
    q=load(a.parity_dir/"summary.json")
    if (not q["complete"] or not q["qualified"] or q["commit"]!=commit
            or q["model"]!=str(model) or q["workload_sha256"]!=digest(manifest)
            or set(q["results"])!={str(b) for b in WIDTHS}
            or any(not quality_gate(r,int(b)) or not value_activation(r["activation"],"value",(f"{b}x256",))
                   for b,r in q["results"].items())
            or not nll_gate(q["nll"]["paired"],q["nll"]["value"],"direct")
            or not value_activation(q["nll"]["value"]["activation"],"value",("32x256",))):
        p.error("Value-only candidate did not pass numerical qualification")
    probe=json.loads(subprocess.check_output([sys.executable,"-c",
        "import json; from benchmarks.run_linux_fused_w8a8_ablation import runtime_probe; print(json.dumps(runtime_probe()))"],
        text=True,timeout=120))
    if probe!=q["runtime"] or probe!=proof["runtime"]: p.error("Runtime mismatch")
    a.output_dir.mkdir(parents=True)
    save(a.output_dir/"workload.json",manifest)
    meta=dict(schema=1,model=str(model),runtime=probe,commit=commit,workload_sha256=digest(manifest),
              profiles=PROFILES,batch_budget=4096,records=[],activation={},wave_metrics={},complete=False)
    save(a.output_dir/"summary.json",meta)
    reports={}
    try:
        for name,selected in PROFILES.items():
            folder=a.output_dir/name
            cmd=[sys.executable,"-u","-m","benchmarks.run_linux_value_attention",
                 "--serve-profile",name,"--model-path",str(model),"--port",str(a.port)]
            rec=run_engine(name,model,a.port,folder,manifest,a.startup_timeout,launch_command=cmd,
                           checkpoint=checkpoint_writer(a.port,folder/"case_metrics.json"))
            meta["records"].append(rec)
            reports[name]=load(folder/"report.json")
            validate_report(reports[name],manifest)
            metrics=load(folder/"final_server_metrics.json")
            state=verify_serving(name,metrics,selected=selected)
            if not value_activation(state,selected,("32x256",)) or metrics["idle_coalesce"]["configured_ms"]!=0:
                raise ValueError("Unexpected serving activation")
            meta["activation"][name]=state
            marker="[Isocline Infer] W8A8 calibration: "
            records=[json.loads(line.split(marker,1)[1]) for line in
                     (folder/"server.log").read_text(errors="replace").splitlines() if marker in line]
            if len(records)!=1 or any(records[0][k]!=q["calibration"][k] for k in
                    ("calibration_sha256","alpha","projections","tokens")):
                raise ValueError("Serving calibration mismatch")
            meta["wave_metrics"][name]=measure_deltas(load(folder/"case_metrics.json"),reports[name])
            save(a.output_dir/"summary.json",meta)
            time.sleep(a.cooldown_seconds)
        meta["comparison"]=summarize(reports,meta["records"],profiles=PROFILES)
        meta["all_fixed_budget"]=all(r["fixed_budget_qualified"] for r in meta["comparison"])
        meta["complete"]=True
    except Exception as exc:
        meta["error"]=repr(exc)
        raise
    finally:
        save(a.output_dir/"summary.json",meta)
        print(json.dumps(meta,indent=2),flush=True)
    if not meta["all_fixed_budget"]: raise SystemExit("Fixed-budget qualification failed")


if __name__=="__main__":
    main()
