"""Controlled, sequential FP16/INT8/INT4 A/B using existing HTTP workload."""
import argparse
import csv
import json
import os
from pathlib import Path
import re
import shutil
import socket
import statistics
import subprocess
import sys
import time
import urllib.request

MODES = ("fp16","int8","int4")
COMMON = {
    "ISOCLINE_INFER_BATCHED_GRAPH":"1",
    "ISOCLINE_INFER_PADDED_GRAPH":"1",
    "ISOCLINE_INFER_GRAPH_GREEDY":"1",
    "ISOCLINE_INFER_REUSE_GRAPH_METADATA":"1",
    "ISOCLINE_INFER_MAX_CONTEXT_PADDING_RATIO":"3",
    "ISOCLINE_INFER_MAX_DECODE_GRAPHS":"12",
    "ISOCLINE_INFER_GRAPH_PROFILE":"0",
    "ISOCLINE_INFER_PROFILE":"0",
    "ISOCLINE_INFER_DEBUG":"0",
    "ISOCLINE_INFER_VECTORIZED_DECODE":"1",
    "ISOCLINE_INFER_NATIVE_RMSNORM":"1",
    "ISOCLINE_INFER_FUSED_RESIDUAL_RMSNORM":"1",
    "ISOCLINE_INFER_FUSED_SWIGLU":"1",
    "ISOCLINE_INFER_NATIVE_PAGED_ATTENTION":"0",
    "ISOCLINE_INFER_INT4_GROUP_SIZE":"64",
    "PYTHONUTF8":"1",
    "PYTHONIOENCODING":"utf-8",
}
EXPECTED_REQUESTS=64
EXPECTED_TOKENS=6400


def mode_env(base, mode, profile):
    if mode not in MODES: raise ValueError("Unknown precision mode")
    env=dict(base)
    env.update(COMMON)
    env.update(ISOCLINE_INFER_WEIGHT_QUANTIZATION=mode,
               ISOCLINE_INFER_INT8_BACKEND="adaptive" if mode=="int8" else "reference",
               ISOCLINE_INFER_INT4_BACKEND="adaptive" if mode=="int4" else "reference",
               ISOCLINE_INFER_INT4_DISPATCH_PROFILE=str(profile))
    env.pop("CUDA_LAUNCH_BLOCKING",None)
    return env


def idle_port(port):
    # Refuse to interfere with any existing local service.
    with socket.socket(socket.AF_INET,socket.SOCK_STREAM) as sock:
        sock.settimeout(.5)
        return sock.connect_ex(("127.0.0.1",port))!=0


def get_json(port,path,timeout=3):
    # Never send local benchmark requests through a configured HTTP proxy.
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(f"http://127.0.0.1:{port}{path}",timeout=timeout) as r:
        return json.load(r)


def ensure_graph_settings(metrics):
    graph=metrics["scheduler"]["kv"]["decode_graphs"]
    required={"registry_capacity":12,"max_context_padding_ratio":3,
              "metadata_reuse_enabled":True,"padded_enabled":True,
              "profile_enabled":False}
    for k,v in required.items():
        if graph.get(k)!=v:
            raise ValueError(f"Expected graph setting {k}={v}; got {graph.get(k)!r}")
    return graph


def verify_backend_log(text,mode,expected):
    if mode=="int8":
        marker=f"INT8 backend requested: adaptive; adaptive modules: {expected}/{expected}"
        if marker not in text:
            raise ValueError("INT8 adaptive activation not confirmed in server startup log")
    elif mode=="int4":
        marker=f"INT4 backend: adaptive; native modules: {expected}/{expected}"
        if marker not in text:
            raise ValueError("INT4 adaptive activation not confirmed in server startup log")
    elif "Weight quantization: INT4" in text or "Weight quantization: INT8" in text:
        raise ValueError("FP16 control appears to be quantized")


def parse_benchmark(text, mode, trial):
    def match(pattern):
        m=re.search(pattern,text,re.MULTILINE)
        if m is None: raise ValueError(f"Missing benchmark field: {pattern}")
        return m
    done=match(r"^Successful:\s*(\d+)/(\d+)\s*\|\s*Elapsed:\s*([\d.]+)s")
    if (int(done[1]),int(done[2]))!=(EXPECTED_REQUESTS,EXPECTED_REQUESTS):
        raise ValueError("Not every benchmark request succeeded")
    elapsed=float(done[3])
    tps=float(match(r"^Aggregate TPS:\s*([\d.]+)")[1])
    if elapsed<=0 or tps<=0:
        raise ValueError("Invalid time or throughput")
    timings={}
    for textkey,key in (("TTFT proxy","ttft"),
                        ("Completion latency","completion"),
                        ("Client queue delay","queue")):
        m=match(r"^"+textkey+r": p50=([\d.]+)s p95=([\d.]+)s")
        timings[key+"_p50_s"]=float(m[1]);timings[key+"_p95_s"]=float(m[2])
    delta=json.JSONDecoder().raw_decode(text.split("Graph delta:",1)[1].lstrip())[0]
    graph_coverage=float(match(r"^Graph coverage:\s*([\d.]+)%")[1])
    metrics=json.JSONDecoder().raw_decode(text.split("Final metrics:",1)[1].lstrip())[0]
    graph=ensure_graph_settings(metrics)
    if re.search(r"^Idle ownership invariants: True\s*$",text,re.MULTILINE) is None:
        raise ValueError("KV/prefix-cache idle ownership invariant failed")
    if (metrics["completed"]!=EXPECTED_REQUESTS or metrics["accepted"]!=EXPECTED_REQUESTS
        or metrics["outstanding_requests"]!=0 or metrics.get("fatal_error")
        or not metrics["ready"] or any(metrics.get(k,0)!=0 for k in ("failed","rejected","cancelled"))):
        raise ValueError("Server metrics indicate failed or incomplete workload")
    tokens=metrics["generated_tokens"]
    if not 0<tokens<=EXPECTED_TOKENS or abs(tokens/elapsed-tps)>.2:
        raise ValueError("Benchmark throughput inconsistent with server token accounting")
    if delta["replays"]<=0 or graph.get("greedy_replays",0)<=0:
        raise ValueError("Greedy CUDA Graph execution was not observed")
    total=delta["replays"]+delta["fallbacks"]
    if abs(100*delta["replays"]/total-graph_coverage)>.02:
        raise ValueError("Graph coverage inconsistent with counters")
    current=graph["memory_current"]
    initial=graph["memory_at_init"]
    return dict(mode=mode,trial=trial,successful=EXPECTED_REQUESTS,
                generated_tokens=tokens,expected_token_budget=EXPECTED_TOKENS,
                full_token_budget=tokens==EXPECTED_TOKENS,
                elapsed_s=elapsed, aggregate_tps=tps,
                graph_coverage_pct=graph_coverage,
                captures=delta["captures"],replays=delta["replays"],
                fallbacks=delta["fallbacks"],
                padded_replays=delta["padded_replays"],
                real_rows=delta["real_rows"],padding_rows=delta["padding_rows"],
                initial_allocated_mib=initial["allocated_mib"],
                current_allocated_mib=current["allocated_mib"],
                peak_allocated_mib=current["peak_allocated_mib"],
                peak_reserved_mib=current["peak_reserved_mib"],
                prefix_hit_rate=metrics["scheduler"]["prefix"]["request_hit_rate"],
                idle_invariants=True, **timings)


def wait_ready(process,port,timeout):
    deadline=time.monotonic()+timeout
    while time.monotonic()<deadline:
        if process.poll() is not None:
            raise RuntimeError(f"Server exited during startup ({process.returncode})")
        try:
            h=get_json(port,"/health")
            if h.get("status")=="ok":
                return get_json(port,"/metrics")
        except (OSError,ValueError):
            pass
        time.sleep(.5)
    raise TimeoutError("Server did not become healthy; inspect server log")


def stop_child(process):
    if process.poll() is not None:
        return
    # Only stop the specific server child started by this runner.
    # No taskkill /IM or process-name-based shutdown.
    process.terminate()
    try: process.wait(timeout=20)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=20)


def run_one(args, output, root, mode, trial, expected):
    stem=f"{mode}_r{trial}"
    server_log=output/f"{stem}_server.log"
    bench_log=output/f"{stem}_benchmark.log"
    if not idle_port(args.port):
        raise RuntimeError(f"Port {args.port} is already in use; stop your existing server first")
    env=mode_env(os.environ,mode,Path(args.profile).resolve())
    selected={k:env[k] for k in sorted(set(COMMON)|{
        "ISOCLINE_INFER_WEIGHT_QUANTIZATION","ISOCLINE_INFER_INT8_BACKEND",
        "ISOCLINE_INFER_INT4_BACKEND","ISOCLINE_INFER_INT4_DISPATCH_PROFILE"})}
    (output/f"{stem}_env.json").write_text(json.dumps(selected,indent=2),encoding="utf-8")
    command=[sys.executable,"-u","run_server.py","--host","127.0.0.1",
             "--port",str(args.port),"--threads",str(args.threads),"--loop","selector"]
    print(f"\n[{stem}] Starting fresh server; startup log: {server_log}",flush=True)
    with server_log.open("wb") as server_out:
        process=subprocess.Popen(command,cwd=root,env=env,stdout=server_out,
                                 stderr=subprocess.STDOUT)
        try:
            before=wait_ready(process,args.port,args.startup_timeout)
            ensure_graph_settings(before)
            if before["outstanding_requests"]!=0 or before["completed"]!=0 or before["accepted"]!=0:
                raise RuntimeError("Expected a fresh idle server before benchmark")
            verify_backend_log(server_log.read_text(encoding="utf-8",errors="replace"),mode,expected)
            print(f"[{stem}] Healthy. Running 64 requests, concurrency 32, same staggered workload.",flush=True)
            benchmark=[sys.executable,"-u","-m","benchmarks.benchmark_padded_graph",
                       "--base-url",f"http://127.0.0.1:{args.port}",
                       "--model","qwen2.5-0.5b","--requests","64",
                       "--concurrency","32","--interval",".12","--seed","42",
                       "--timeout","200","--blocks","1024"]
            with bench_log.open("wb") as bench_out:
                subprocess.run(benchmark,cwd=root,env=env,stdout=bench_out,
                               stderr=subprocess.STDOUT,timeout=args.benchmark_timeout,check=True)
            result=parse_benchmark(bench_log.read_text(encoding="utf-8",errors="replace"),mode,trial)
            if not result["full_token_budget"]:
                print(f"[{stem}] Warning: actual generated tokens differ from 6400; compare workload carefully",flush=True)
            print(f"[{stem}] TPS={result['aggregate_tps']:.2f}, "
                  f"initial allocation={result['initial_allocated_mib']:.2f} MiB, "
                  f"graph coverage={result['graph_coverage_pct']:.2f}%",flush=True)
            return result
        finally:
            stop_child(process)


def write_results(output,results):
    (output/"results.json").write_text(json.dumps(results,indent=2),encoding="utf-8")
    if results:
        with (output/"results.csv").open("w",encoding="utf-8",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(results[0]))
            writer.writeheader();writer.writerows(results)
    summary={}
    for mode in MODES:
        rows=[r for r in results if r["mode"]==mode]
        if rows:
            summary[mode]={"valid_trials":len(rows),
                **{f"median_{key}":statistics.median(r[key] for r in rows) for key in
                   ("aggregate_tps","ttft_p50_s","ttft_p95_s","completion_p50_s",
                    "graph_coverage_pct","initial_allocated_mib","peak_allocated_mib")},
                "all_full_token_budget":all(r["full_token_budget"] for r in rows)}
    (output/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profile",default="int4_dispatch_sm86_g64.json")
    p.add_argument("--output-dir",default="precision_serving_ab_v6")
    p.add_argument("--repeats",type=int,default=1,choices=(1,2,3))
    p.add_argument("--threads",type=int,default=1)
    p.add_argument("--port",type=int,default=8000)
    p.add_argument("--startup-timeout",type=float,default=300)
    p.add_argument("--benchmark-timeout",type=float,default=900)
    p.add_argument("--cooldown",type=float,default=10)
    args=p.parse_args()
    if args.threads<1 or not 1<=args.port<=65535 or min(args.startup_timeout,args.benchmark_timeout)<=0 or args.cooldown<0:
        p.error("Invalid runtime setting")
    root=Path.cwd()
    for path in (root/"run_server.py",root/"benchmarks/benchmark_padded_graph.py",Path(args.profile)):
        if not path.is_file(): p.error(f"Missing expected file: {path}")
    if not idle_port(args.port): p.error(f"Port {args.port} is busy. Stop your existing server.")
    # Current local config is authoritative: never overwrite scheduler settings.
    from isocline_infer.server.config import ServerConfig
    from isocline_infer.config import ModelConfig
    c=ServerConfig()
    expected_settings={"num_blocks":1024,"block_size":16,"max_running_requests":32,
                       "enable_prefix_cache":True,"model_name":"qwen2.5-0.5b"}
    for k,v in expected_settings.items():
        if getattr(c,k,None)!=v:
            p.error(f"ServerConfig.{k} must be {v!r} for historical workload; got {getattr(c,k,None)!r}")
    if c.request_timeout_seconds<180:
        p.error("Set ServerConfig.request_timeout_seconds >= 180 for this workload")
    cfg=ModelConfig.from_pretrained(c.model_path)
    if cfg.num_hidden_layers!=24 or cfg.hidden_size!=896 or cfg.intermediate_size!=4864:
        p.error("Expected original Qwen2.5-0.5B checkpoint")
    expected=7*cfg.num_hidden_layers
    output=Path(args.output_dir).resolve()
    archive=Path(str(output)+".zip")
    if output.exists() or archive.exists(): p.error("Output directory/archive already exists; select a new name")
    output.mkdir(parents=True)
    manifest=dict(model=c.model_name,model_path=str(c.model_path),server_config=vars(c),
                  repeats=args.repeats,threads=args.threads,common_env=COMMON,
                  workload=dict(requests=64,concurrency=32,interval=.12,seed=42,expected_tokens=6400),
                  historical=dict(fp16_tps=164.29,int8_tps=161.48),
                  benchmark_script=str(root/"benchmarks/benchmark_padded_graph.py"),
                  notes="Fresh server per run; old harness, cold graph captures included. Native paged attention disabled deliberately in all modes.")
    (output/"manifest.json").write_text(json.dumps(manifest,indent=2,default=str),encoding="utf-8")
    results=[]
    try:
        for trial in range(1,args.repeats+1):
            # Rotate mode order across repeats to reduce ordering bias.
            shift=(trial-1)%3
            for mode in MODES[shift:]+MODES[:shift]:
                results.append(run_one(args,output,root,mode,trial,expected))
                write_results(output,results)
                if len(results)<args.repeats*len(MODES): time.sleep(args.cooldown)
    finally:
        summary=write_results(output,results)
        shutil.make_archive(str(output),"zip",root_dir=output.parent,base_dir=output.name)
        print(f"\nResults archive: {archive}",flush=True)
        print(json.dumps(summary,indent=2),flush=True)
    if len(results)!=args.repeats*len(MODES):
        raise RuntimeError("Incomplete benchmark")
    print("ALL PRECISION SERVING BENCHMARKS PASSED",flush=True)


if __name__=="__main__":
    main()
