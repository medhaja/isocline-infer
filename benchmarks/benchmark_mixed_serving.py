"""Measure V7 mixed policies with V6's identical cold-server workload."""
import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import time

from benchmarks.benchmark_precision_serving import (COMMON,idle_port,wait_ready,
    ensure_graph_settings,stop_child,parse_benchmark,mode_env)
from isocline_infer.models.native_mixed_policy import PRESETS,policy_for,projection_counts


def run_policy(root,out,args,name,trial,layers):
    stem=f"{name}_r{trial}"
    server_log=out/f"{stem}_server.log"
    bench_log=out/f"{stem}_benchmark.log"
    if not idle_port(args.port):
        raise RuntimeError("Benchmark port is busy; stop the existing server")
    env=mode_env(os.environ,"int4",Path(args.profile).resolve())
    env.update(ISOCLINE_INFER_WEIGHT_QUANTIZATION="mixed",
               ISOCLINE_INFER_MIXED_POLICY=name,
               ISOCLINE_INFER_INT8_BACKEND="adaptive",
               ISOCLINE_INFER_INT4_BACKEND="adaptive")
    (out/f"{stem}_env.json").write_text(json.dumps({
        k:v for k,v in env.items() if k.startswith("ISOCLINE_INFER_") or k in COMMON},indent=2),encoding="utf-8")
    command=[sys.executable,"-u","run_server.py","--host","127.0.0.1",
             "--port",str(args.port),"--threads",str(args.threads),"--loop","selector"]
    counts=projection_counts(policy_for(name),layers)
    with server_log.open("wb") as log:
        print(f"[{stem}] Starting fresh mixed server",flush=True)
        proc=subprocess.Popen(command,cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT)
        try:
            before=wait_ready(proc,args.port,300)
            ensure_graph_settings(before)
            if before["outstanding_requests"]!=0 or before["completed"]!=0 or before["accepted"]!=0:
                raise ValueError("Expected fresh idle server")
            text=server_log.read_text(encoding="utf-8",errors="replace")
            marker=f"Mixed native modules: INT8={counts['int8']}/{counts['int8']}; INT4={counts['int4']}/{counts['int4']}"
            if marker not in text or f"Mixed policy: {name};" not in text:
                raise ValueError("Mixed native activation not confirmed")
            print(f"[{stem}] Native activation confirmed. Running workload.",flush=True)
            cmd=[sys.executable,"-u","-m","benchmarks.benchmark_padded_graph",
                 "--base-url",f"http://127.0.0.1:{args.port}","--model","qwen2.5-0.5b",
                 "--requests","64","--concurrency","32","--interval",".12","--seed","42",
                 "--timeout","200","--blocks","1024"]
            with bench_log.open("wb") as log2:
                subprocess.run(cmd,cwd=root,env=env,stdout=log2,stderr=subprocess.STDOUT,timeout=900,check=True)
            result=parse_benchmark(bench_log.read_text(encoding="utf-8",errors="replace"),name,trial)
            print(f"[{stem}] TPS={result['aggregate_tps']:.2f} initial={result['initial_allocated_mib']:.2f} MiB graph={result['graph_coverage_pct']:.2f}%",flush=True)
            return result
        finally:
            stop_child(proc)


def write_results(out,results):
    (out/"results.json").write_text(json.dumps(results,indent=2),encoding="utf-8")
    if results:
        with (out/"results.csv").open("w",newline="",encoding="utf-8") as f:
            w=csv.DictWriter(f,fieldnames=list(results[0]));w.writeheader();w.writerows(results)
    summary={}
    for name in PRESETS:
        r=[x for x in results if x["mode"]==name]
        if r:
            summary[name]={"valid_trials":len(r),
                **{f"median_{key}":statistics.median(x[key] for x in r)
                   for key in ("aggregate_tps","ttft_p50_s","ttft_p95_s","completion_p50_s",
                               "initial_allocated_mib","peak_allocated_mib","graph_coverage_pct")},
                "all_full_token_budget":all(x["full_token_budget"] for x in r)}
    (out/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    return summary


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--profile",default="int4_dispatch_sm86_g64.json")
    p.add_argument("--policies",nargs="+",choices=PRESETS,default=list(PRESETS))
    p.add_argument("--repeats",type=int,choices=(1,2,3),default=1)
    p.add_argument("--threads",type=int,default=1)
    p.add_argument("--port",type=int,default=8000)
    p.add_argument("--output-dir",default="mixed_serving_ab_v7")
    args=p.parse_args()
    root=Path.cwd()
    if args.threads<1 or not 1<=args.port<=65535:p.error("Invalid runtime arguments")
    for path in (root/"run_server.py",root/"benchmarks/benchmark_padded_graph.py",Path(args.profile)):
        if not path.is_file():p.error(f"Missing {path}")
    if not idle_port(args.port):p.error("Stop your existing server")
    from isocline_infer.server.config import ServerConfig
    from isocline_infer.config import ModelConfig
    c=ServerConfig()
    for key,value in dict(num_blocks=1024,block_size=16,max_running_requests=32,
                          enable_prefix_cache=True,model_name="qwen2.5-0.5b").items():
        if getattr(c,key,None)!=value:p.error(f"Expected ServerConfig.{key}={value!r}")
    if c.request_timeout_seconds<180:p.error("Server config timeout must be >=180s")
    config=ModelConfig.from_pretrained(c.model_path)
    if (config.num_hidden_layers,config.hidden_size,config.intermediate_size)!=(24,896,4864):
        p.error("Expected Qwen2.5-0.5B configuration")
    out=Path(args.output_dir).resolve()
    if out.exists() or Path(str(out)+".zip").exists():p.error("Output exists; use another output directory")
    out.mkdir(parents=True)
    names=list(dict.fromkeys(args.policies))
    (out/"manifest.json").write_text(json.dumps(dict(server_config=vars(c),common_env=COMMON,
         policies={name:policy_for(name) for name in names},threads=args.threads,
         workload=dict(requests=64,concurrency=32,interval=.12,seed=42,expected_tokens=6400),
         repeats=args.repeats),indent=2,default=str),encoding="utf-8")
    results=[]
    try:
        for trial in range(1,args.repeats+1):
            shift=(trial-1)%len(names)
            for name in names[shift:]+names[:shift]:
                results.append(run_policy(root,out,args,name,trial,config.num_hidden_layers))
                write_results(out,results)
                if len(results)<args.repeats*len(names):time.sleep(10)
    finally:
        summary=write_results(out,results)
        shutil.make_archive(str(out),"zip",root_dir=out.parent,base_dir=out.name)
        print(f"Results archive: {out}.zip",flush=True)
        print(json.dumps(summary,indent=2),flush=True)
    if len(results)!=len(names)*args.repeats:raise RuntimeError("Incomplete mixed benchmark")
    print("ALL MIXED SERVING BENCHMARKS PASSED",flush=True)

if __name__=="__main__":main()
