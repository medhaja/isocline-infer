"""Fresh-server FP16 KV versus INT8 native KV, identical V10 fixed32 workload."""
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
    p.add_argument("--output-dir",default="v2_m3b_serving_ab")
    p.add_argument("--repeats",type=int,choices=(1,2,3),default=2)
    p.add_argument("--include-fp16-native",action="store_true")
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
    root=Path.cwd();out=Path(a.output_dir).resolve()
    if out.exists() or Path(str(out)+".zip").exists():p.error("Use new output directory")
    out.mkdir(parents=True)
    arms=["fp16_kv","int8_kv"]
    if a.include_fp16_native:arms.append("fp16_native_kv")
    old_common=dict(COMMON)
    overlay="ISOCLINE_INFER_INT4_TILED_PROFILE"
    old_overlay=os.environ.pop(overlay,None)
    results=[]
    try:
        for trial in range(1,a.repeats+1):
            order=arms if trial%2 else list(reversed(arms))
            for arm in order:
                COMMON["ISOCLINE_INFER_KV_CACHE_DTYPE"]="int8" if arm=="int8_kv" else "fp16"
                COMMON["ISOCLINE_INFER_NATIVE_PAGED_ATTENTION"]="1" if arm=="fp16_native_kv" else "0"
                folder=out/arm;folder.mkdir(exist_ok=True)
                print(f"KV benchmark arm: {arm}",flush=True)
                r=run_one(a,root,folder,a.mode,"fixed32",trial)
                stem=f"fixed32_{a.mode}_r{trial}"
                log=(folder/f"{stem}_server.log").read_text(encoding="utf-8",errors="replace")
                data=json.loads((folder/f"{stem}_requests.json").read_text(encoding="utf-8"))
                pool=data["after"]["scheduler"]["kv"]["pool_memory_mib"]
                expected=102.0 if arm=="int8_kv" else 192.0
                if abs(pool-expected)>.001:
                    raise RuntimeError(f"Unexpected physical pool {pool} MiB for {arm}")
                if ("KV cache: int8 native; persistent pool" in log)!=(arm=="int8_kv"):
                    raise RuntimeError("Incorrect KV startup marker")
                r.update(arm=arm,kv_pool_mib=pool)
                results.append(r)
                (out/"results.json").write_text(json.dumps(results,indent=2,allow_nan=False),encoding="utf-8")
                if len(results)<len(arms)*a.repeats:time.sleep(a.cooldown)
        keys=("aggregate_tps","ttft_p50_s","ttft_p95_s","completion_p95_s","initial_allocated_mib",
              "peak_allocated_mib","graph_coverage_pct","kv_pool_mib")
        summary={arm:{k:statistics.median(r[k] for r in results if r["arm"]==arm) for k in keys} for arm in arms}
        full=all(r["full_token_budget"] for r in results)
        summary["equal_token_budget"]=full
        summary["int8_vs_fp16_tps"]=summary["int8_kv"]["aggregate_tps"]/summary["fp16_kv"]["aggregate_tps"] if full else None
        (out/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False),encoding="utf-8")
        print(json.dumps(summary,indent=2),flush=True)
        if not full:print("Unequal token budgets: no comparable speedup claim",flush=True)
    finally:
        COMMON.clear();COMMON.update(old_common)
        if old_overlay is not None:os.environ[overlay]=old_overlay
        shutil.make_archive(str(out),"zip",root_dir=out.parent,base_dir=out.name)
        print(f"Results archive: {out}.zip",flush=True)
    print("ALL M3B KV SERVING A/B WORKLOADS COMPLETED",flush=True)
if __name__=="__main__":main()
