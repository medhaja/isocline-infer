"""Fresh-server FP16, INT8 G32, and qualified M4C mixed KV routes."""
import argparse
import json
import os
from pathlib import Path
import shutil
import statistics
import time
from benchmarks.benchmark_release_serving import COMMON,run_one

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profile",default="int4_dispatch_sm86_g64.json")
    p.add_argument("--checkpoint-root",default="checkpoints/isocline_infer_v9")
    p.add_argument("--mode",choices=("fp16","int4"),default="int4")
    p.add_argument("--output-dir",default="v2_m4c_serving_ab")
    p.add_argument("--repeats",type=int,choices=(1,2,3),default=2)
    p.add_argument("--quality",default="v2_m4c_quality_summary.json")
    p.add_argument("--threads",type=int,default=1)
    p.add_argument("--port",type=int,default=8000)
    p.add_argument("--startup-timeout",type=float,default=300)
    p.add_argument("--benchmark-timeout",type=float,default=900)
    p.add_argument("--cooldown",type=float,default=10)
    a=p.parse_args()
    if a.threads<1 or a.cooldown<0 or min(a.startup_timeout,a.benchmark_timeout)<=0 or not 1<=a.port<=65535:
        p.error("Invalid runtime settings")
    from isocline_infer.server.config import ServerConfig
    from isocline_infer.config import ModelConfig
    cfg=ServerConfig()
    required=dict(model_name="qwen2.5-0.5b",num_blocks=1024,block_size=16,max_running_requests=32,
                  max_batched_tokens=256,prefill_chunk_size=128,max_pending_requests=64,
                  max_stream_buffer=64,max_prompt_tokens=4096,max_output_tokens=1024,enable_prefix_cache=True)
    for k,v in required.items():
        if getattr(cfg,k,None)!=v:p.error(f"Expected ServerConfig.{k}={v!r}")
    if cfg.request_timeout_seconds<180:p.error("Server timeout must be >=180s")
    m=ModelConfig.from_pretrained(cfg.model_path)
    if (m.num_hidden_layers,m.hidden_size,m.intermediate_size,m.num_key_value_heads,m.head_dim)!=(24,896,4864,2,64):
        p.error("Expected Qwen2.5-0.5B")
    quality=json.loads(Path(a.quality).read_text(encoding="utf-8"))
    allowed=("mixed_native","mixed_dense")
    if quality.get("schema")!=1 or quality.get("mode")!="k8g8_v4a16" or quality.get("max_raw_rmse_gate")!=.12:
        p.error("Invalid M4C quality summary")
    def good(s):
        return (s.get("passes") is True and s["max_relative_logit_rmse"]<=.12 and
                s["top1_agreement"]>=.90 and s["top5_inclusion"]>=.95 and
                s["samples"]==3*(quality["steps"]+1) and s["graph_replays"]>0)
    selected=[arm for arm in allowed if all(any(r.get("arm")==arm and good(r)
                for r in quality[suite]) for suite in ("original","holdout"))]
    if selected!=quality.get("selected"):
        p.error("Inconsistent quality selection")
    if not selected:
        print("No qualified M4C native route; serving benchmark skipped",flush=True)
        return
    root=Path.cwd();out=Path(a.output_dir).resolve()
    if out.exists() or Path(str(out)+".zip").exists():p.error("Use new output directory")
    out.mkdir(parents=True)
    arms=["fp16_kv","int8_g32_native",*selected]
    old_common=dict(COMMON)
    overlay="ISOCLINE_INFER_INT4_TILED_PROFILE"
    old_overlay=os.environ.pop(overlay,None)
    results=[]
    try:
        for trial in range(1,a.repeats+1):
            order=arms if trial%2 else list(reversed(arms))
            for arm in order:
                if arm=="fp16_kv":
                    mode,backend="fp16","reference"
                elif arm=="int8_g32_native":
                    mode,backend="int8_g32","reference"
                else:
                    mode,backend="k8g8_v4a16",arm.split("_",1)[1]
                COMMON["ISOCLINE_INFER_KV_CACHE_DTYPE"]=mode
                COMMON["ISOCLINE_INFER_INT8_KV_DECODE"]="native"
                COMMON["ISOCLINE_INFER_MIXED_KV_DECODE"]=backend
                COMMON["ISOCLINE_INFER_NATIVE_PAGED_ATTENTION"]="0"
                folder=out/arm;folder.mkdir(exist_ok=True)
                print(f"KV benchmark arm: {arm}",flush=True)
                r=run_one(a,root,folder,a.mode,"fixed32",trial)
                stem=f"fixed32_{a.mode}_r{trial}"
                log=(folder/f"{stem}_server.log").read_text(encoding="utf-8",errors="replace")
                data=json.loads((folder/f"{stem}_requests.json").read_text(encoding="utf-8"))
                pool=data["after"]["scheduler"]["kv"]["pool_memory_mib"]
                expected={"fp16":192.0,"int8_g32":108.0,"k8g8_v4a16":96.0}[mode]
                if abs(pool-expected)>.001:
                    raise RuntimeError(f"Unexpected physical pool {pool} MiB for {arm}")
                if mode=="k8g8_v4a16" and f"KV cache: {mode} {backend}; persistent pool" not in log:
                    raise RuntimeError("Incorrect mixed KV startup marker")
                if mode=="int8_g32" and "KV cache: int8_g32 native; persistent pool" not in log:
                    raise RuntimeError("Incorrect INT8 startup marker")
                if mode=="fp16" and ("KV cache: int8" in log or "KV cache: k8" in log):
                    raise RuntimeError("Unexpected compressed route in FP16 control")
                r.update(arm=arm,kv_pool_mib=pool)
                results.append(r)
                (out/"results.json").write_text(json.dumps(results,indent=2,allow_nan=False),encoding="utf-8")
                if len(results)<len(arms)*a.repeats:time.sleep(a.cooldown)
        keys=("aggregate_tps","ttft_p50_s","ttft_p95_s","completion_p95_s","initial_allocated_mib",
              "peak_allocated_mib","graph_coverage_pct","kv_pool_mib")
        summary={arm:{k:statistics.median(r[k] for r in results if r["arm"]==arm) for k in keys} for arm in arms}
        full=all(r["full_token_budget"] for r in results)
        summary["equal_token_budget"]=full
        summary["speedup_vs_fp16"]={arm:summary[arm]["aggregate_tps"]/summary["fp16_kv"]["aggregate_tps"] if full else None for arm in selected}
        summary["speedup_vs_int8_g32"]={arm:summary[arm]["aggregate_tps"]/summary["int8_g32_native"]["aggregate_tps"] if full else None for arm in selected}
        (out/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False),encoding="utf-8")
        print(json.dumps(summary,indent=2),flush=True)
        if not full:print("Unequal token budgets: no comparable speedup claim",flush=True)
    finally:
        COMMON.clear();COMMON.update(old_common)
        if old_overlay is not None:os.environ[overlay]=old_overlay
        shutil.make_archive(str(out),"zip",root_dir=out.parent,base_dir=out.name)
        print(f"Results archive: {out}.zip",flush=True)
    print("ALL M4C MIXED KV SERVING WORKLOADS COMPLETED",flush=True)
if __name__=="__main__":main()
