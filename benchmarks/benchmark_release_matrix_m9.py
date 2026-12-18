"""Conservative V2 release matrix. Reuse the proven V10/M4C/M7B/M8B HTTP harnesses."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace
import statistics
import subprocess
import sys
import time

from isocline_infer.checkpoint_format import read_checkpoint_metadata, resolve_checkpoint_path

SMALL_PROFILES={
    "fp16_weights_fp16_kv": ("fp16","fp16",192.0),
    "int8_weights_fp16_kv": ("int8","fp16",192.0),
    "int4_weights_fp16_kv": ("int4","fp16",192.0),
    "int4_weights_int8_g32_kv": ("int4","int8_g32",108.0),
    "int4_weights_mixed_kv": ("int4","k8g8_v4a16",96.0),
}
LARGE_CASES_15=("original_short_c1","holdout_short_c4","original_long_c1",
                "original_long_c4","holdout_mixed_c4")
SMALL_METRICS=("aggregate_tps","ttft_p50_s","ttft_p95_s","completion_p50_s",
               "completion_p95_s","initial_allocated_mib","peak_allocated_mib",
               "peak_reserved_mib","graph_coverage_pct","kv_pool_mib","startup_seconds")


def emit(**value):print(json.dumps(value,allow_nan=False),flush=True)


def write(path,value):Path(path).write_text(json.dumps(value,indent=2,allow_nan=False),encoding="utf-8")


def sha256(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def exact_quality_gate(record,steps):
    return (record.get("passes") is True and record["max_relative_logit_rmse"]<=.12 and
            record["top1_agreement"]>=.90 and record["top5_inclusion"]>=.95 and
            record["samples"]==3*(steps+1) and record["graph_replays"]>0)


def qualify_cache(quality):
    """Reuse M4C prior original+holdout evidence, do not claim broad accuracy."""
    if (quality.get("schema")!=1 or quality.get("mode")!="k8g8_v4a16"
            or quality.get("max_raw_rmse_gate")!=.12 or quality.get("top1_gate")!=.9
            or quality.get("top5_gate")!=.95):raise ValueError("Unexpected M4C quality evidence")
    def good(arm):
        return all(any(r.get("arm")==arm and exact_quality_gate(r,quality["steps"])
                       for r in quality[suite]) for suite in ("original","holdout"))
    return {"int8_g32":good("int8_g32"),"k8g8_v4a16":good("mixed_native") and
            "mixed_native" in quality.get("selected",[])}


def summarize_small(rows,expected,quality=None):
    quality=quality or {}
    grouped={}
    for name in expected:
        selected=[r for r in rows if r["profile"]==name]
        if not selected:continue
        full=[r for r in selected if r["full_token_budget"]]
        result=dict(trials=len(selected),full_budget_trials=len(full),
                    all_full_token_budget=len(full)==len(selected),
                    generated_tokens=[r["generated_tokens"] for r in selected],
                    successful=sum(r["successful"] for r in selected),
                    **{k:statistics.median(r[k] for r in selected) for k in SMALL_METRICS})
        result["median_full_budget_tps"]=statistics.median(r["aggregate_tps"] for r in full) if full else None
        result["combined_cache_quality_pass"]=quality.get(selected[0]["kv"])
        grouped[name]=result
    for name,result in grouped.items():
        for baseline in ("fp16_weights_fp16_kv","int4_weights_fp16_kv"):
            ref=grouped.get(baseline)
            valid=ref and ref["all_full_token_budget"] and result["all_full_token_budget"] and (
                ref["trials"]==result["trials"]==expected[name] and
                result["combined_cache_quality_pass"] is not False and ref["combined_cache_quality_pass"] is not False)
            result["speedup_vs_"+baseline]=result["aggregate_tps"]/ref["aggregate_tps"] if valid else None
    return grouped


def run_small(a,report,folder):
    from benchmarks.benchmark_release_serving import COMMON,run_one
    from isocline_infer.server.config import ServerConfig
    from isocline_infer.config import ModelConfig
    cfg=ServerConfig()
    expected=dict(model_name="qwen2.5-0.5b",num_blocks=1024,block_size=16,max_running_requests=32,
                  max_batched_tokens=256,prefill_chunk_size=128,max_pending_requests=64,
                  max_stream_buffer=64,max_prompt_tokens=4096,max_output_tokens=1024,enable_prefix_cache=True)
    for k,v in expected.items():
        if getattr(cfg,k,None)!=v:raise RuntimeError(f"V10 benchmark expects ServerConfig.{k}={v!r}")
    if cfg.request_timeout_seconds<180:raise RuntimeError("Server timeout below 180 seconds")
    m=ModelConfig.from_pretrained(cfg.model_path)
    if (m.num_hidden_layers,m.hidden_size,m.intermediate_size,m.num_key_value_heads,m.head_dim)!=(24,896,4864,2,64):
        raise RuntimeError("Expected 0.5B Qwen checkpoint")
    quality_path=Path(a.m4c_quality)
    qualified=qualify_cache(json.loads(quality_path.read_text(encoding="utf-8-sig")))
    if not all(qualified.values()):
        raise RuntimeError("Prior M4C quality evidence did not qualify compressed candidates")
    report["prior_cache_evidence"]=dict(path=str(quality_path),sha256=sha256(quality_path),
                                        qualified=qualified,note="M4C prior smoke quality used FP16 weights, not combined INT4+KV.")
    folder.mkdir()
    # Separate child releases its CUDA context before HTTP measurements.
    quality_output=folder/"combined_cache_quality.json"
    quality_log=folder/"combined_cache_quality.log"
    command=[sys.executable,"-u","-m","benchmarks.benchmark_release_cache_quality_m9",
             "--profile",str(Path(a.profile).resolve()),"--output",str(quality_output)]
    with quality_log.open("w",encoding="utf-8") as log:
        subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=a.benchmark_timeout)
    combined=json.loads(quality_output.read_text(encoding="utf-8"))
    if not combined.get("complete") or combined.get("weights")!="int4_adaptive_g64":
        raise RuntimeError("Incomplete combined INT4+KV smoke quality")
    new_quality={mode:all(any(r.get("arm")==mode and exact_quality_gate(r,combined["steps"])
                     for r in combined[s]) for s in ("original","holdout"))
                     for mode in ("int8_g32","k8g8_v4a16")}
    if new_quality!=combined.get("qualified"):raise RuntimeError("Combined quality gate inconsistent")
    report["combined_cache_quality"]=combined
    emit(stage="combined_cache_quality",qualified=new_quality)
    write(a.output,report)
    profiles=dict(SMALL_PROFILES)
    # Optional V1 GPTQ-style packed checkpoint: include if present/valid,
    # otherwise record omission rather than silently substituting weights.
    checkpoint=resolve_checkpoint_path(Path(a.checkpoint_root)/"gptq_block")
    if checkpoint.exists():
        info, _ = read_checkpoint_metadata(checkpoint)
        if info.get("mode")!="gptq_block" or info.get("format")!="isocline-infer-packed-v1" or info.get("group_size")!=64:
            raise RuntimeError("Unexpected GPTQ-style checkpoint manifest")
        profiles["gptq_style_int4_fp16_kv"]=("gptq_block","fp16",192.)
        report["gptq_checkpoint"]="included"
    else:
        report["gptq_checkpoint"]="omitted: local V9 GPTQ-style checkpoint not found"
    old=dict(COMMON)
    COMMON.update(ISOCLINE_INFER_ATTENTION_PRECISION="legacy",ISOCLINE_INFER_GRAPH_MAX_CONTEXT="512",
                  ISOCLINE_INFER_LONG_GRAPH_MAX_BATCH="4",ISOCLINE_INFER_NATIVE_PAGED_ATTENTION_D128="0",
                  ISOCLINE_INFER_PREFILL_ATTENTION="reference",ISOCLINE_INFER_NATIVE_PAGED_ATTENTION="0",
                  ISOCLINE_INFER_INT8_KV_DECODE="native")
    root=Path.cwd()
    expected_count={n:a.repeats for n in profiles}
    report["small_profiles"]=list(profiles)
    try:
        for trial in range(1,a.repeats+1):
            names=list(profiles)
            if trial%2==0:names.reverse()
            for name in names:
                weight,kv,pool=profiles[name]
                COMMON["ISOCLINE_INFER_KV_CACHE_DTYPE"]=kv
                COMMON["ISOCLINE_INFER_MIXED_KV_DECODE"]="native" if kv=="k8g8_v4a16" else "reference"
                sub=folder/name
                sub.mkdir(exist_ok=True)
                print(f"M9 0.5B fixed32 profile {name} trial {trial}",flush=True)
                result=run_one(a,root,sub,weight,"fixed32",trial)
                stem=f"fixed32_{weight}_r{trial}"
                data=json.loads((sub/f"{stem}_requests.json").read_text(encoding="utf-8"))
                log=(sub/f"{stem}_server.log").read_text(encoding="utf-8",errors="replace")
                actual=data["after"]["scheduler"]["kv"]["pool_memory_mib"]
                if abs(actual-pool)>.001:raise RuntimeError(f"Incorrect KV pool {actual}, expected {pool}")
                if kv=="int8_g32" and "KV cache: int8_g32 native; persistent pool" not in log:
                    raise RuntimeError("Missing INT8 G32 native marker")
                if kv=="k8g8_v4a16" and "KV cache: k8g8_v4a16 native; persistent pool" not in log:
                    raise RuntimeError("Missing mixed KV native marker")
                if kv=="fp16" and ("KV cache: int8" in log or "KV cache: k8" in log):
                    raise RuntimeError("Unexpected compressed KV in FP16 cache arm")
                result.update(profile=name,weight=weight,kv=kv,kv_pool_mib=actual)
                report["small_trials"].append(result)
                report["small_summary"]=summarize_small(report["small_trials"],expected_count,new_quality)
                write(a.output,report)
                emit(stage="small_trial",**result)
                time.sleep(a.cooldown)
    finally:
        COMMON.clear();COMMON.update(old)
    report["small_complete"]=len(report["small_trials"])==sum(expected_count.values())
    report["small_equal_budget"]=report["small_complete"] and all(r["full_token_budget"] for r in report["small_trials"])


def summarize_large(cases,signature,exact_ids):
    result={}
    for name,case in cases.items():
        rows=case["trials"]
        expected=signature(case["warmup"]["requests"])
        all_attempts=[case["warmup"],*rows,*case["capture_excluded"]]
        parity=all(signature(r["requests"])==expected for r in all_attempts)
        budget=bool(rows) and all(r["full_token_budget"] for r in rows)
        capture_free=bool(rows) and all(r["graph"]["captures"]==0 for r in rows)
        full=bool(case["complete"] and capture_free and budget)
        entry=dict(repeat_parity=parity,exact_token_ids=exact_ids,
                   full_token_budget=budget,capture_free=capture_free,complete=case["complete"],
                   timing_comparable=full and parity,successful=sum(len(r["requests"]) for r in rows),
                   total_output_tokens=sum(sum(x["tokens"] for x in r["requests"]) for r in rows),
                   graph_replays=sum(r["graph"]["replays"] for r in rows),
                   **{k:statistics.median(r[k] for r in rows) if rows else None
                      for k in ("aggregate_tps","ttft_p50_s","completion_p50_s")})
        entry["peak_allocated_mib"]=max((r["graph"]["memory"]["peak_allocated_mib"] for r in rows),default=None)
        entry["peak_reserved_mib"]=max((r["graph"]["memory"]["peak_reserved_mib"] for r in rows),default=None)
        result[name]=entry
    return result


def run_large(a,report,folder):
    from benchmarks import benchmark_native_d128_serving_m8b as m8b
    from benchmarks import benchmark_long_graph_serving_m7b as m7b
    folder.mkdir()
    if "1.5b" in a.large_models:
        # Reuse the audited M8B server with the conservative graph limit
        # that did not exhibit the original C4 drift in M8B's 512 trial.
        args=SimpleNamespace(model=a.model_1_5b,profile=a.profile,port=a.port,
                             startup_timeout=a.startup_timeout,repeats=a.repeats)
        arm=m8b.run_arm(args,"reference512",folder/"qwen-1.5b_reference512",list(LARGE_CASES_15))
        result=summarize_large(arm["cases"],m8b.signature,True)
        report["large_models"]["1.5b"]=dict(profile="streaming_int4_fp32_attention_fp16_kv",
                 graph_limit=512,preflight_pass=arm["preflight"]["preflight"]["passed"],
                 summary=result,arm=arm)
        emit(stage="large_model_summary",model="1.5b",summary=result)
        write(a.output,report);time.sleep(a.cooldown)
    if "3b" in a.large_models:
        # M7B validated the legacy/2048 graph route for 3B. This is a
        # tested benchmark profile; do not alter global engine defaults.
        arm=m7b.run_arm(a,a.model_3b,"qwen2.5-3b","legacy",2048,folder)
        result=summarize_large(arm["cases"],m7b.signature,False)
        report["large_models"]["3b"]=dict(profile="streaming_int4_legacy_attention_fp16_kv",
                 graph_limit=2048,preflight_pass=arm["preflight"]["result"]["passed"],
                 summary=result,arm=arm)
        emit(stage="large_model_summary",model="3b",summary=result)
        write(a.output,report)
    report["large_complete"]=all(m in report["large_models"] and
        report["large_models"][m]["preflight_pass"] and all(r["complete"] for r in
            report["large_models"][m]["summary"].values()) for m in a.large_models)
    report["large_repeat_parity"]=all(r["repeat_parity"] for m in report["large_models"].values()
                                    for r in m["summary"].values())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profile",default="int4_dispatch_sm86_g64.json")
    p.add_argument("--checkpoint-root",default="checkpoints/isocline_infer_v9")
    p.add_argument("--m4c-quality",default="v2_m4c_quality_summary.json")
    p.add_argument("--regression",default="v2_m9_regression_summary.json")
    p.add_argument("--model-1-5b",default="models/qwen-1.5b")
    p.add_argument("--model-3b",default="models/qwen-3b")
    p.add_argument("--large-models",nargs="+",choices=("1.5b","3b"),default=["1.5b","3b"])
    p.add_argument("--section",choices=("all","small","large"),default="all")
    p.add_argument("--repeats",type=int,choices=(1,2,3),default=2)
    p.add_argument("--threads",type=int,default=1)
    p.add_argument("--port",type=int,default=8000)
    p.add_argument("--startup-timeout",type=float,default=300)
    p.add_argument("--benchmark-timeout",type=float,default=900)
    p.add_argument("--cooldown",type=float,default=5)
    p.add_argument("--output",default="v2_m9_summary.json")
    p.add_argument("--output-dir",default="v2_m9_runs")
    a=p.parse_args()
    if not Path(a.profile).is_file():p.error("Missing validated INT4 profile")
    if not Path(a.regression).is_file():p.error("Run M9 full regression first")
    regression=json.loads(Path(a.regression).read_text(encoding="utf-8"))
    if not regression.get("all_tests_passed"):p.error("Full regression gate not passed")
    # Apply only to this benchmark process and its children.
    for k in tuple(os.environ):
        if k.startswith("ISOCLINE_INFER_"):del os.environ[k]
    os.environ.pop("CUDA_LAUNCH_BLOCKING",None)
    os.environ.update(PYTHONUTF8="1",PYTHONIOENCODING="utf-8")
    folder=Path(a.output_dir).resolve()
    if folder.exists():p.error("Choose a new --output-dir")
    folder.mkdir()
    report=dict(schema=1,section=a.section,repeats=a.repeats,
        regression=regression,small_trials=[],small_summary={},large_models={},
        complete=False,production_defaults_changed=False,
        experimental_not_promoted=["D128 native","speculative decoding","INT4 tensor tiled overlay"])
    try:
        if a.section in ("all","small"):run_small(a,report,folder/"small")
        if a.section in ("all","large"):run_large(a,report,folder/"large")
        report["complete"]=True
    finally:
        write(a.output,report)
    emit(stage="final",complete=report["complete"],
         small_complete=report.get("small_complete"),small_equal_budget=report.get("small_equal_budget"),
         combined_cache_quality=report.get("combined_cache_quality",{}).get("qualified"),
         large_complete=report.get("large_complete"),large_repeat_parity=report.get("large_repeat_parity"))
    print("M9 RELEASE MATRIX COMPLETE; review all gates before release",flush=True)


if __name__=="__main__":main()
