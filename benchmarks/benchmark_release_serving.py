"""Fresh-server V1 release benchmark: historical and fixed-token-cap workloads."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys
import time

from isocline_infer.checkpoint_format import read_checkpoint_metadata, resolve_checkpoint_path

from benchmarks.benchmark_precision_serving import (
    COMMON,idle_port,wait_ready,ensure_graph_settings,stop_child,
    parse_benchmark,mode_env,verify_backend_log,
)

MODES=("fp16","int8","int4","activation_weighted","gptq_block","quality550")
PACKED=("activation_weighted","gptq_block","quality550")
WORKLOADS={
    "historical":dict(requests=64,concurrency=32,interval=.12,seed=42,expected_tokens=6400),
    "fixed32":dict(requests=128,concurrency=32,interval=.06,cap=32,expected_tokens=4096),
}
COUNTS={"activation_weighted":(168,0),"gptq_block":(168,0),"quality550":(96,72)}


def release_env(base,mode,profile,checkpoint_root):
    if mode not in MODES:
        raise ValueError("Unknown benchmark precision")
    env=mode_env(base,mode if mode not in PACKED else "int4",profile)
    env.pop("ISOCLINE_INFER_QUANTIZED_CHECKPOINT",None)
    env.pop("ISOCLINE_INFER_MIXED_POLICY",None)
    if mode in PACKED:
        env.update(ISOCLINE_INFER_WEIGHT_QUANTIZATION="checkpoint",
                   ISOCLINE_INFER_QUANTIZED_CHECKPOINT=str(resolve_checkpoint_path(Path(checkpoint_root)/mode)),
                   ISOCLINE_INFER_INT4_BACKEND="adaptive",
                   ISOCLINE_INFER_INT8_BACKEND="adaptive")
    return env


def verify_startup(text,mode):
    if mode not in PACKED:
        verify_backend_log(text,mode,168)
        if "Packed checkpoint:" in text:
            raise ValueError("Original precision control unexpectedly loaded a packed checkpoint")
        return
    n4,n8=COUNTS[mode]
    if (f"Packed checkpoint: {mode}; INT4={n4}, INT8={n8}, FP16=0" not in text or
        f"Checkpoint native modules: INT4={n4}/{n4}; INT8={n8}/{n8}" not in text):
        raise ValueError("Packed checkpoint/native backend not confirmed in server startup")
    if re.search(r"^Loading model.*\.safetensors\s*$",text,re.MULTILINE):
        raise ValueError("Packed checkpoint startup appears to have opened original FP weights")


def _p95(values):
    return sorted(values)[max(0,math.ceil(.95*len(values))-1)]


def parse_fixed_record(record, mode, trial, requests=128, cap=32, blocks=1024):
    """Validate per-request SSE usage and cross-check final server counters."""
    if record.get("requested")!=requests or record.get("cap")!=cap:
        raise ValueError("Unexpected fixed workload parameters")
    rows=record["requests"]
    if record["failures"] or len(rows)!=requests or sorted(r["index"] for r in rows)!=list(range(requests)):
        raise ValueError("Fixed workload requests incomplete")
    elapsed=record["elapsed_s"]
    if not math.isfinite(elapsed) or elapsed<=0:
        raise ValueError("Invalid elapsed time")
    for r in rows:
        if (type(r["tokens"]) is not int or not 0<r["tokens"]<=cap
            or r["limit"]!=cap or r["finish_reason"] not in ("length","stop")):
            raise ValueError("Invalid per-request token accounting")
        if any(not math.isfinite(r[k]) or r[k]<0 for k in ("ttft_s","completion_s","queue_s")):
            raise ValueError("Invalid timing")
        if r["ttft_s"]>r["completion_s"]:
            raise ValueError("First-token proxy after completion")
    before,after=record["before"],record["after"]
    for k in ("accepted","completed","generated_tokens","outstanding_requests"):
        if before.get(k)!=0:
            raise ValueError("Fixed workload did not start with fresh counters")
    generated=sum(r["tokens"] for r in rows)
    if (after.get("accepted")!=requests or after.get("completed")!=requests or
        after.get("generated_tokens")!=generated or after.get("outstanding_requests")!=0 or
        not after.get("ready") or after.get("fatal_error") or
        any(after.get(k,0)!=0 for k in ("failed","rejected","cancelled"))):
        raise ValueError("Fixed workload server/client counters disagree")
    graph=ensure_graph_settings(after)
    old=before["scheduler"]["kv"]["decode_graphs"]
    keys=("captures","replays","fallbacks","padded_replays","real_rows","padding_rows")
    delta={k:graph[k]-old.get(k,0) for k in keys}
    if min(delta.values())<0 or delta["replays"]<=0 or graph.get("greedy_replays",0)<=old.get("greedy_replays",0):
        raise ValueError("Expected valid greedy graph execution")
    kv,prefix=after["scheduler"]["kv"],after["scheduler"]["prefix"]
    idle=(kv["active_requests"]==0 and kv["request_block_references"]==0 and
          kv["free_blocks"]+kv["used_physical_blocks"]==blocks and
          kv["used_physical_blocks"]==prefix["cached_blocks"]==prefix["evictable_blocks"])
    if not idle:
        raise ValueError("Fixed workload idle ownership invariant failed")
    initial,current=graph["memory_at_init"],graph["memory_current"]
    early=sum(r["tokens"]<cap for r in rows)
    result=dict(mode=mode,trial=trial,successful=requests,generated_tokens=generated,
         expected_token_budget=requests*cap,full_token_budget=early==0,
         elapsed_s=elapsed,aggregate_tps=generated/elapsed,
         graph_coverage_pct=100*delta["replays"]/(delta["replays"]+delta["fallbacks"]),
         **delta,initial_allocated_mib=initial["allocated_mib"],
         current_allocated_mib=current["allocated_mib"],peak_allocated_mib=current["peak_allocated_mib"],
         peak_reserved_mib=current["peak_reserved_mib"],prefix_hit_rate=prefix["request_hit_rate"],
         idle_invariants=True,short_requests=early,
         finish_length=sum(r["finish_reason"]=="length" for r in rows),
         finish_stop=sum(r["finish_reason"]=="stop" for r in rows))
    for src,dst in (("ttft_s","ttft"),("completion_s","completion"),("queue_s","queue")):
        values=[r[src] for r in rows]
        result[dst+"_p50_s"]=statistics.median(values)
        result[dst+"_p95_s"]=_p95(values)
    return result


def run_one(args,root,out,mode,workload,trial):
    stem=f"{workload}_{mode}_r{trial}"
    server_log=out/f"{stem}_server.log"
    bench_log=out/f"{stem}_benchmark.log"
    data_path=out/f"{stem}_requests.json"
    if not idle_port(args.port):
        raise RuntimeError("Benchmark port is already in use; no other server was stopped")
    env=release_env(os.environ,mode,Path(args.profile).resolve(),Path(args.checkpoint_root).resolve())
    selected=set(COMMON)|{"ISOCLINE_INFER_WEIGHT_QUANTIZATION","ISOCLINE_INFER_INT8_BACKEND",
                          "ISOCLINE_INFER_INT4_BACKEND","ISOCLINE_INFER_INT4_DISPATCH_PROFILE",
                          "ISOCLINE_INFER_QUANTIZED_CHECKPOINT"}
    snapshot={k:env[k] for k in sorted(selected) if k in env}
    snapshot["other_isocline_infer_variable_names"]=sorted(
        k for k in env if k.startswith("ISOCLINE_INFER_") and k not in selected)
    (out/f"{stem}_env.json").write_text(json.dumps(snapshot,indent=2),encoding="utf-8")
    cmd=[sys.executable,"-u","run_server.py","--host","127.0.0.1",
         "--port",str(args.port),"--threads",str(args.threads),"--loop","selector"]
    print(f"[{stem}] Fresh server starting",flush=True)
    with server_log.open("wb") as log:
        t=time.perf_counter()
        proc=subprocess.Popen(cmd,cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT)
        try:
            before=wait_ready(proc,args.port,args.startup_timeout)
            startup=time.perf_counter()-t
            ensure_graph_settings(before)
            if any(before.get(k)!=0 for k in ("accepted","completed","outstanding_requests","generated_tokens")):
                raise RuntimeError("Benchmark must begin with a fresh idle server")
            verify_startup(server_log.read_text(encoding="utf-8",errors="replace"),mode)
            w=WORKLOADS[workload]
            module=("benchmarks.benchmark_padded_graph" if workload=="historical"
                    else "benchmarks.benchmark_fixed_token_http")
            cmd=[sys.executable,"-u","-m",module,"--base-url",f"http://127.0.0.1:{args.port}",
                 "--model","qwen2.5-0.5b","--requests",str(w["requests"]),
                 "--concurrency",str(w["concurrency"]),"--interval",str(w["interval"]),
                 "--timeout","200"]
            cmd+=(["--seed","42","--blocks","1024"] if workload=="historical"
                  else ["--cap",str(w["cap"]),"--result",str(data_path)])
            print(f"[{stem}] Healthy after {startup:.2f}s; starting HTTP workload",flush=True)
            with bench_log.open("wb") as log2:
                subprocess.run(cmd,cwd=root,env=env,stdout=log2,stderr=subprocess.STDOUT,
                               check=True,timeout=args.benchmark_timeout)
            if workload=="historical":
                r=parse_benchmark(bench_log.read_text(encoding="utf-8",errors="replace"),mode,trial)
                r.update(short_requests=None,finish_length=None,finish_stop=None)
            else:
                r=parse_fixed_record(json.loads(data_path.read_text(encoding="utf-8")),mode,trial)
            r.update(workload=workload,startup_seconds=startup)
            print(f"[{stem}] {r['aggregate_tps']:.2f} TPS; "
                  f"{r['generated_tokens']}/{r['expected_token_budget']} tokens; "
                  f"initial {r['initial_allocated_mib']:.2f} MiB; "
                  f"graph {r['graph_coverage_pct']:.2f}%",flush=True)
            if not r["full_token_budget"]:
                print(f"[{stem}] Short outputs: do not compare as an equal-output workload.",flush=True)
            return r
        finally:
            stop_child(proc)


def summarize(results):
    summary={}
    for w in WORKLOADS:
        sub={}
        for mode in MODES:
            rows=[r for r in results if r["workload"]==w and r["mode"]==mode]
            if not rows:
                continue
            full=[r for r in rows if r["full_token_budget"]]
            metrics=("aggregate_tps","startup_seconds","ttft_p50_s","ttft_p95_s",
                     "completion_p50_s","completion_p95_s","initial_allocated_mib",
                     "peak_allocated_mib","graph_coverage_pct","generated_tokens")
            sub[mode]=dict(valid_trials=len(rows),full_budget_trials=len(full),
                           all_full_token_budget=len(full)==len(rows),
                           **{"median_"+k:statistics.median(r[k] for r in rows) for k in metrics},
                           median_full_budget_tps=(statistics.median(r["aggregate_tps"] for r in full)
                                                   if full else None))
        if sub:
            summary[w]=sub
    return summary


def write_results(out,results):
    (out/"results.json").write_text(json.dumps(results,indent=2,allow_nan=False),encoding="utf-8")
    if results:
        keys=list(dict.fromkeys(k for r in results for k in r))
        with (out/"results.csv").open("w",encoding="utf-8",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=keys)
            writer.writeheader();writer.writerows(results)
    summary=summarize(results)
    (out/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False),encoding="utf-8")
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint-root",default="checkpoints/isocline_infer_v9")
    p.add_argument("--profile",default="int4_dispatch_sm86_g64.json")
    p.add_argument("--output-dir",default="release_serving_v10")
    p.add_argument("--modes",nargs="+",choices=MODES,default=list(MODES))
    p.add_argument("--workloads",nargs="+",choices=WORKLOADS,default=list(WORKLOADS))
    p.add_argument("--repeats",type=int,choices=(1,2,3),default=1)
    p.add_argument("--threads",type=int,default=1)
    p.add_argument("--port",type=int,default=8000)
    p.add_argument("--startup-timeout",type=float,default=300)
    p.add_argument("--benchmark-timeout",type=float,default=900)
    p.add_argument("--cooldown",type=float,default=10)
    a=p.parse_args()
    if (a.threads<1 or not 1<=a.port<=65535 or a.cooldown<0 or
        min(a.startup_timeout,a.benchmark_timeout)<=0 or
        len(set(a.modes))!=len(a.modes) or len(set(a.workloads))!=len(a.workloads)):
        p.error("Invalid runtime settings or duplicate modes/workloads")
    root=Path.cwd()
    for path in (root/"run_server.py",root/"benchmarks/benchmark_padded_graph.py",
                 root/"benchmarks/benchmark_fixed_token_http.py",Path(a.profile)):
        if not path.is_file():p.error(f"Missing {path}")
    if not idle_port(a.port):p.error("Stop existing server before benchmarking")
    from isocline_infer.server.config import ServerConfig
    from isocline_infer.config import ModelConfig
    cfg=ServerConfig()
    expected=dict(model_name="qwen2.5-0.5b",num_blocks=1024,block_size=16,max_running_requests=32,
                  max_batched_tokens=256,prefill_chunk_size=128,max_pending_requests=64,
                  max_stream_buffer=64,max_prompt_tokens=4096,max_output_tokens=1024,
                  enable_prefix_cache=True)
    for k,v in expected.items():
        if getattr(cfg,k,None)!=v:p.error(f"Expected ServerConfig.{k}={v!r}")
    if cfg.request_timeout_seconds<180:p.error("Server config timeout must be >=180s")
    model=ModelConfig.from_pretrained(cfg.model_path)
    if (model.num_hidden_layers,model.hidden_size,model.intermediate_size)!=(24,896,4864):
        p.error("Expected Qwen2.5-0.5B configuration")
    checkpoints={}
    for mode in a.modes:
        if mode not in PACKED:continue
        folder=resolve_checkpoint_path(Path(a.checkpoint_root)/mode)
        try:
            m, _ = read_checkpoint_metadata(folder)
        except (FileNotFoundError, ValueError) as exc:
            p.error(str(exc))
        if m.get("mode")!=mode or m.get("format")!="isocline-infer-packed-v1" or m.get("group_size")!=64:
            p.error(f"Incorrect checkpoint manifest: {folder}")
        checkpoints[mode]=m
    out=Path(a.output_dir).resolve()
    archive=Path(str(out)+".zip")
    if out.exists() or archive.exists():p.error("Output exists; use a different --output-dir")
    out.mkdir(parents=True)
    manifest=dict(server_config=vars(cfg),common_env=COMMON,modes=a.modes,
        workloads={w:WORKLOADS[w] for w in a.workloads},threads=a.threads,
        repeats=a.repeats,checkpoints=checkpoints,
        notes="Fresh process per mode/workload/trial; cold CUDA graph captures included. "
              "Native paged attention disabled for historical comparability. "
              "Fixed32 is an equal-output comparison only when all requests reach cap.")
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2,default=str),encoding="utf-8")
    total=len(a.modes)*len(a.workloads)*a.repeats
    results=[]
    try:
        for trial in range(1,a.repeats+1):
            shift=(trial-1)%len(a.modes)
            ordered=a.modes[shift:]+a.modes[:shift]
            for workload in a.workloads:
                for mode in ordered:
                    results.append(run_one(a,root,out,mode,workload,trial))
                    write_results(out,results)
                    if len(results)<total:time.sleep(a.cooldown)
    finally:
        summary=write_results(out,results)
        shutil.make_archive(str(out),"zip",root_dir=out.parent,base_dir=out.name)
        print(f"Results archive: {archive}",flush=True)
        print(json.dumps(summary,indent=2),flush=True)
    if len(results)!=total:raise RuntimeError("Incomplete release benchmark")
    print("ALL RELEASE SERVING WORKLOADS COMPLETED",flush=True)


if __name__=="__main__":
    main()
