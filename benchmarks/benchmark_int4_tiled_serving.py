"""Fresh-server A/B using the V10 fixed32 controlled workload."""
import argparse
import json
import os
from pathlib import Path
import shutil
import statistics
import time
from benchmarks.benchmark_release_serving import run_one
from isocline_infer.kernels.int4_tiled_profile import load_overlay
from isocline_infer.checkpoint_format import read_checkpoint_metadata, resolve_checkpoint_path

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profile",default="int4_dispatch_sm86_g64.json")
    p.add_argument("--overlay",default="int4_tiled_sm86_g64_m2.json")
    p.add_argument("--checkpoint-root",default="checkpoints/isocline_infer_v9")
    p.add_argument("--mode",choices=("int4","activation_weighted","gptq_block","quality550"),default="int4")
    p.add_argument("--output-dir",default="v2_m2_serving_ab")
    p.add_argument("--repeats",type=int,choices=(1,2,3),default=2)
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
    expected=dict(model_name="qwen2.5-0.5b",num_blocks=1024,block_size=16,max_running_requests=32,
                  max_batched_tokens=256,prefill_chunk_size=128,max_pending_requests=64,
                  max_stream_buffer=64,max_prompt_tokens=4096,max_output_tokens=1024,enable_prefix_cache=True)
    for k,v in expected.items():
        if getattr(cfg,k,None)!=v:p.error(f"Expected ServerConfig.{k}={v!r}")
    if cfg.request_timeout_seconds<180:p.error("Server timeout must be >=180s")
    model=ModelConfig.from_pretrained(cfg.model_path)
    if (model.num_hidden_layers,model.hidden_size,model.intermediate_size)!=(24,896,4864):
        p.error("Expected Qwen2.5-0.5B")
    overlay=Path(a.overlay).resolve()
    routes=load_overlay(overlay,a.profile)
    if not routes:p.error("No selected routes")
    if a.mode!="int4":
        folder=resolve_checkpoint_path(Path(a.checkpoint_root)/a.mode)
        try:
            m, _ = read_checkpoint_metadata(folder)
        except (ValueError, FileNotFoundError) as exc:
            p.error(str(exc))
        if m.get("mode")!=a.mode or m.get("group_size")!=64 or m.get("format")!="isocline-infer-packed-v1":
            p.error("Invalid V9 packed checkpoint")
    root=Path.cwd();out=Path(a.output_dir).resolve()
    if out.exists() or Path(str(out)+".zip").exists():p.error("Use an unused output directory")
    out.mkdir(parents=True)
    results=[]
    flag="ISOCLINE_INFER_INT4_TILED_PROFILE";prior=os.environ.get(flag)
    try:
        for trial in range(1,a.repeats+1):
            order=("baseline","tiled") if trial%2 else ("tiled","baseline")
            for arm in order:
                folder=out/arm;folder.mkdir(exist_ok=True)
                if arm=="tiled":os.environ[flag]=str(overlay)
                else:os.environ.pop(flag,None)
                r=run_one(a,root,folder,a.mode,"fixed32",trial)
                log=(folder/f"fixed32_{a.mode}_r{trial}_server.log").read_text(encoding="utf-8",errors="replace")
                marker=f"INT4 tiled overlay enabled: {len(routes)} routes"
                if (marker in log)!=(arm=="tiled"):raise RuntimeError("Incorrect tiled startup marker")
                r.update(arm=arm,overlay_path=str(overlay) if arm=="tiled" else None)
                results.append(r)
                (out/"results.json").write_text(json.dumps(results,indent=2,allow_nan=False),encoding="utf-8")
                if len(results)<2*a.repeats:time.sleep(a.cooldown)
        full=all(r["full_token_budget"] for r in results)
        metrics=("aggregate_tps","ttft_p50_s","ttft_p95_s","completion_p95_s","initial_allocated_mib","peak_allocated_mib","graph_coverage_pct")
        summary={arm:{k:statistics.median(r[k] for r in results if r["arm"]==arm) for k in metrics}
                 for arm in ("baseline","tiled")}
        summary["equal_token_budget"]=full
        summary["throughput_speedup"]=summary["tiled"]["aggregate_tps"]/summary["baseline"]["aggregate_tps"] if full else None
        (out/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False),encoding="utf-8")
        print(json.dumps(summary,indent=2),flush=True)
        if not full:print("Unequal output budgets: no equal-workload throughput claim",flush=True)
    finally:
        if prior is None:os.environ.pop(flag,None)
        else:os.environ[flag]=prior
        shutil.make_archive(str(out),"zip",root_dir=out.parent,base_dir=out.name)
        print(f"Results archive: {out}.zip",flush=True)
    print("ALL M2 SERVING A/B WORKLOADS COMPLETED",flush=True)
if __name__=="__main__":main()
