"""Compare 512 vs 2048 context graphs on real 1.5B/3B HTTP streaming."""
import argparse
import asyncio
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

from benchmarks.benchmark_precision_serving import idle_port,wait_ready,stop_child

CAP=16
CASES={"short_c1":1,"long_c1":1,"long_c4":4}
MODULE="benchmarks.benchmark_long_graph_serving_m7b"


def prompt(case,i):
    instruction=("Write a detailed technical explanation of continuous batching, "
                 "GPU memory management and paged attention. Use complete sentences.")
    if case.startswith("long"):
        instruction=("Paged attention manages physically noncontiguous KV cache blocks. "
                     "Continuous batching schedules tokens from independent requests. ")*55+instruction
    return instruction+f" Example number {i+1}."


def write(path,value):
    Path(path).write_text(json.dumps(value,indent=2,allow_nan=False),encoding="utf-8")


def emit(value):
    print(json.dumps(value,allow_nan=False),flush=True)


def child_env(profile,limit,precision):
    # No stale checkpoint, experimental kernel, tiled overlay, or compressed
    # cache settings inherited from earlier experiments.
    env={k:v for k,v in os.environ.items() if not k.startswith("ISOCLINE_INFER_")}
    env.update(ISOCLINE_INFER_WEIGHT_QUANTIZATION="int4_stream",ISOCLINE_INFER_INT4_BACKEND="adaptive",
               ISOCLINE_INFER_INT4_GROUP_SIZE="64",ISOCLINE_INFER_INT4_LOAD_ROWS="512",
               ISOCLINE_INFER_INT4_DISPATCH_PROFILE=str(Path(profile).resolve()),
               ISOCLINE_INFER_KV_CACHE_DTYPE="fp16",ISOCLINE_INFER_PREFILL_ATTENTION="reference",
               ISOCLINE_INFER_ATTENTION_PRECISION=precision,ISOCLINE_INFER_BATCHED_GRAPH="1",
               ISOCLINE_INFER_PADDED_GRAPH="1",ISOCLINE_INFER_GRAPH_GREEDY="1",
               ISOCLINE_INFER_REUSE_GRAPH_METADATA="1",ISOCLINE_INFER_VECTORIZED_DECODE="1",
               ISOCLINE_INFER_MAX_DECODE_GRAPHS="8",ISOCLINE_INFER_GRAPH_MAX_CONTEXT=str(limit),
               ISOCLINE_INFER_LONG_GRAPH_MAX_BATCH="4",ISOCLINE_INFER_MAX_CONTEXT_PADDING_RATIO="2.0",
               ISOCLINE_INFER_NATIVE_PAGED_ATTENTION="0",ISOCLINE_INFER_NATIVE_RMSNORM="0",
               ISOCLINE_INFER_FUSED_RESIDUAL_RMSNORM="0",ISOCLINE_INFER_FUSED_SWIGLU="0")
    return env


def serve(a):
    import torch
    import uvicorn
    from isocline_infer.config import ModelConfig
    from isocline_infer.server.app import create_app
    from isocline_infer.server.config import ServerConfig
    from isocline_infer.server.worker import InferenceWorker
    from benchmarks.benchmark_attention_precision_m7a1 import packed_run
    from isocline_infer.models.int4_native_model import NativeInt4Linear

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    cfg=ModelConfig.from_pretrained(a.model)
    if cfg.head_dim!=128:
        raise RuntimeError("Expected Qwen2.5 1.5B/3B head geometry")

    class CheckedWorker(InferenceWorker):
        def _initialize(self):
            super()._initialize()
            if not any(isinstance(m,NativeInt4Linear) for m in self.model.modules()):
                raise RuntimeError("Expected native streaming INT4 projections")
            with torch.inference_mode():
                long_ids=[list(self.tokenizer.encode_chat(
                    [{"role":"user","content":prompt("long_c4",i)}])) for i in range(4)]
                if sum((len(ids)+CAP+15)//16 for ids in long_ids)>384:
                    raise RuntimeError("Four concurrent long prompts exceed KV block budget")
                if any(not 1024<len(ids)<=2000 for ids in long_ids):
                    raise RuntimeError(f"Unexpected long workload lengths: {list(map(len,long_ids))}")
                ids=long_ids[:1]
                if not 1024<len(ids[0])<=2000:
                    raise RuntimeError(f"Long context outside expected bucket: {len(ids[0])}")
                # Real model correctness check: inspect logits before each argmax,
                # including graph replay. This is deliberately outside HTTP timing.
                result=packed_run(self.executor,ids,self.tokenizer,max_new=8)
                graph=self.executor.decode_graphs.stats()
                write(a.preflight,dict(model=a.model,precision=os.environ["ISOCLINE_INFER_ATTENTION_PRECISION"],
                      prompt_tokens=len(ids[0]),result=result,graph=graph,
                      gpu=torch.cuda.get_device_name(),torch=str(torch.__version__)))
                if not result["passed"]:
                    raise RuntimeError("Nonfinite or degenerate preflight")
                if int(os.environ["ISOCLINE_INFER_GRAPH_MAX_CONTEXT"])==2048:
                    if not any("x2048" in key and n>0 for key,n in graph["replays_by_key"].items()):
                        raise RuntimeError("Expected long-context logits graph replay")
    config=ServerConfig(model_path=a.model,model_name=a.name,host="127.0.0.1",port=a.port,
                        num_blocks=384,block_size=16,max_running_requests=4,
                        max_batched_tokens=256,prefill_chunk_size=128,max_prompt_tokens=2048,
                        max_output_tokens=64,enable_prefix_cache=False,request_timeout_seconds=180)
    uvicorn.run(create_app(config,worker_factory=CheckedWorker),host=config.host,port=config.port,
                log_level="warning",access_log=False)


def graph(metrics):
    return metrics["scheduler"]["kv"]["decode_graphs"]


def diff_graph(before,after):
    b,c=graph(before),graph(after)
    def diff(key):
        return {k:n-b.get(key,{}).get(k,0) for k,n in c[key].items()
                if n!=b.get(key,{}).get(k,0)}
    return dict(captures=c["captures"]-b["captures"],replays=c["replays"]-b["replays"],
                greedy_replays=c["greedy_replays"]-b["greedy_replays"],
                keys=diff("replays_by_key"),fallbacks=diff("fallback_reasons"),
                registry_size=c["registry_size"],memory=c["memory_current"])


async def http_cases(port,name,limit,repeats):
    import httpx
    async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}",timeout=200,
                                 limits=httpx.Limits(max_connections=8,max_keepalive_connections=8),
                                 trust_env=False) as client:
        async def metrics():
            for _ in range(100):
                r=await client.get("/metrics")
                r.raise_for_status()
                m=r.json()
                if m["outstanding_requests"]==0:
                    if m.get("fatal_error") or not m["ready"]:
                        raise RuntimeError(f"Worker failed: {m.get('fatal_error')}")
                    if m["scheduler"]["kv"]["free_blocks"]!=384:
                        # Scheduler snapshot may briefly precede request cleanup.
                        await asyncio.sleep(.1)
                        continue
                    return m
                await asyncio.sleep(.1)
            raise RuntimeError("Server did not return to idle")

        async def request(case,i):
            body={"model":name,"messages":[{"role":"user","content":prompt(case,i)}],
                  "temperature":0,"max_tokens":CAP,"stream":True,
                  "stream_options":{"include_usage":True}}
            sent=time.perf_counter()
            first=None;chunks=[];usage=None;finish=None;done=False
            async with client.stream("POST","/v1/chat/completions",json=body) as r:
                r.raise_for_status()
                async for line in r.aiter_lines():
                    if not line.startswith("data:"):continue
                    payload=line[5:].strip()
                    if payload=="[DONE]":
                        done=True
                        break
                    data=json.loads(payload)
                    if "error" in data:raise RuntimeError(data["error"])
                    if data.get("usage") is not None:usage=data["usage"]
                    for choice in data.get("choices",[]):
                        content=choice.get("delta",{}).get("content")
                        if content:
                            if first is None:first=time.perf_counter()-sent
                            chunks.append(content)
                        if choice.get("finish_reason"):finish=choice["finish_reason"]
            if not done or first is None or usage is None or finish is None:
                raise RuntimeError("Incomplete SSE response")
            n=usage["completion_tokens"];p=usage["prompt_tokens"]
            if not 0<n<=CAP or (case.startswith("long") and not 1024<p<=2000):
                raise RuntimeError(f"Wrong workload token counts: {usage}")
            if case.startswith("short") and p>=512:raise RuntimeError("Short prompt exceeds cap")
            return dict(index=i,tokens=n,prompt_tokens=p,finish_reason=finish,text="".join(chunks),
                        ttft_s=first,completion_s=time.perf_counter()-sent)

        async def wave(case,n):
            before=await metrics()
            start=time.perf_counter()
            rows=await asyncio.gather(*(request(case,i) for i in range(n)))
            elapsed=time.perf_counter()-start
            after=await metrics()
            g=diff_graph(before,after)
            if graph(after)["context_buckets"][-1]!=limit:
                raise RuntimeError("Unexpected graph context policy")
            return dict(case=case,concurrency=n,elapsed_s=elapsed,requests=rows,
                        aggregate_tps=sum(r["tokens"] for r in rows)/elapsed,
                        total_tokens=sum(r["tokens"] for r in rows),
                        full_token_budget=all(r["tokens"]==CAP for r in rows),
                        ttft_p50_s=statistics.median(r["ttft_s"] for r in rows),
                        completion_p50_s=statistics.median(r["completion_s"] for r in rows),
                        graph=g)

        results={}
        for case,n in CASES.items():
            warm=await wave(case,n)
            emit(dict(stage="warmup",limit=limit,case=case,graph=warm["graph"]))
            trials=[];excluded=[]
            # A new capture can occur with continuous batching because the
            # scheduler's batch shape varies. Exclude such trials from timing.
            for _ in range(repeats+3):
                row=await wave(case,n)
                if row["graph"]["captures"]:
                    excluded.append(row)
                    emit(dict(stage="capture_excluded",limit=limit,case=case,graph=row["graph"]))
                    continue
                trials.append(row)
                emit(dict(stage="timed",limit=limit,**row))
                if len(trials)==repeats:break
            results[case]=dict(warmup=warm,trials=trials,capture_excluded=excluded,
                complete=len(trials)==repeats)
        return results


def run_arm(a,model,name,precision,limit,output):
    if not idle_port(a.port):
        raise RuntimeError(f"Port {a.port} is already occupied")
    folder=output/f"{name}_{limit}"
    folder.mkdir(exist_ok=False)
    preflight=folder/"preflight.json"
    env=child_env(a.profile,limit,precision)
    command=[sys.executable,"-u","-m",MODULE,"--serve","--model",model,"--name",name,
             "--port",str(a.port),"--preflight",str(preflight)]
    write(folder/"environment.json",{k:v for k,v in env.items() if k.startswith("ISOCLINE_INFER_")})
    start=time.perf_counter()
    with (folder/"server.log").open("w",encoding="utf-8") as log:
        child=subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT)
        try:
            wait_ready(child,a.port,a.startup_timeout)
            startup=time.perf_counter()-start
            result=dict(model=model,name=name,precision=precision,limit=limit,
                        startup_s=startup,preflight=json.loads(preflight.read_text(encoding="utf-8")),
                        cases=asyncio.run(http_cases(a.port,name,limit,a.repeats)))
            write(folder/"results.json",result)
            return result
        finally:
            stop_child(child)


def signature(rows):
    return [(r["index"],r["prompt_tokens"],r["tokens"],r["finish_reason"],r["text"])
            for r in rows]


def compare(a,b):
    p,q=a["preflight"],b["preflight"]
    parity=p["result"]["passed"] and q["result"]["passed"] and p["result"]["tokens"]==q["result"]["tokens"]
    result=dict(preflight_token_parity=bool(parity),preflight_prompt_tokens=p["prompt_tokens"],cases={})
    for name in CASES:
        x,y=a["cases"][name],b["cases"][name]
        trials=x["trials"]+y["trials"]
        expected=signature(x["warmup"]["requests"])
        all_rows=[x["warmup"],y["warmup"],*trials,*x["capture_excluded"],*y["capture_excluded"]]
        text_parity=all(signature(r["requests"])==expected for r in all_rows)
        fixed_budget=all(r["full_token_budget"] for r in trials) and bool(trials)
        coverage=sum(n for r in y["trials"] for k,n in r["graph"]["keys"].items() if "x2048" in k)
        gate=bool(parity and text_parity and fixed_budget and x["complete"] and y["complete"] and
                  (not name.startswith("long") or coverage>0))
        row=dict(text_usage_parity=text_parity,full_token_budget=fixed_budget,
                 baseline_trials=len(x["trials"]),extended_trials=len(y["trials"]),
                 extended_long_graph_replays=coverage,comparable=gate)
        for label,arm in (("baseline",x),("extended",y)):
            rows=arm["trials"]
            row[label]={k:statistics.median(r[k] for r in rows) if rows else None
                    for k in ("aggregate_tps","ttft_p50_s","completion_p50_s")}
            row[label]["peak_allocated_mib"]=max((r["graph"]["memory"]["peak_allocated_mib"] for r in rows),default=None)
            row[label]["peak_reserved_mib"]=max((r["graph"]["memory"]["peak_reserved_mib"] for r in rows),default=None)
        row["speedup"]=row["extended"]["aggregate_tps"]/row["baseline"]["aggregate_tps"] if gate else None
        result["cases"][name]=row
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models",nargs="+",choices=("1.5b","3b"),default=["1.5b","3b"])
    p.add_argument("--model-1-5b",default="models/qwen-1.5b")
    p.add_argument("--model-3b",default="models/qwen-3b")
    p.add_argument("--profile",default="int4_dispatch_sm86_g64.json")
    p.add_argument("--output",default="v2_m7b_summary.json")
    p.add_argument("--output-dir",default="v2_m7b_runs")
    p.add_argument("--repeats",type=int,choices=(1,2,3),default=2)
    p.add_argument("--port",type=int,default=8000)
    p.add_argument("--startup-timeout",type=float,default=300)
    p.add_argument("--serve",action="store_true",help=argparse.SUPPRESS)
    p.add_argument("--model",help=argparse.SUPPRESS)
    p.add_argument("--name",help=argparse.SUPPRESS)
    p.add_argument("--preflight",help=argparse.SUPPRESS)
    a=p.parse_args()
    if a.serve:
        serve(a);return
    if not Path(a.profile).is_file():p.error("Validated INT4 dispatch profile missing")
    if len(set(a.models))!=len(a.models):p.error("Duplicate models")
    paths={"1.5b":a.model_1_5b,"3b":a.model_3b}
    for m in a.models:
        if not (Path(paths[m])/"config.json").is_file():p.error(f"Missing model {paths[m]}")
    output=Path(a.output_dir).resolve()
    if output.exists():p.error("Use --output-dir for a new benchmark run")
    output.mkdir()
    report=dict(schema=1,baseline_context=512,extended_context=2048,cap=CAP,repeats=a.repeats,
                fixed_blocks=384,prefix_cache=False,models={},complete=False)
    try:
        for i,m in enumerate(a.models):
            precision="fp32" if m=="1.5b" else "legacy"
            name=f"qwen2.5-{m}"
            arms={}
            order=(512,2048) if i%2==0 else (2048,512)
            for limit in order:
                print(f"HTTP benchmark {name}: context cap {limit}, attention {precision}",flush=True)
                arms[limit]=run_arm(a,paths[m],name,precision,limit,output)
                time.sleep(3)
            summary=compare(arms[512],arms[2048])
            report["models"][m]=dict(precision=precision,comparison=summary,arms=arms)
            emit(dict(stage="comparison",model=m,**summary))
            write(a.output,report)
        report["complete"]=True
        report["all_comparable"]=all(r["comparable"] for m in report["models"].values()
                                     for r in m["comparison"]["cases"].values())
    finally:
        write(a.output,report)
    print("M7B HTTP BENCHMARK COMPLETE",flush=True)
    if not report["all_comparable"]:
        print("One or more timing gates did not pass; consult summary, no speedup claim for those cases.",flush=True)


if __name__=="__main__":
    main()
