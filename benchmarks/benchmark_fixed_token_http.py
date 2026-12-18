"""Fixed-cap HTTP workload: actual token counts are measured, never assumed."""
import argparse
import asyncio
import json
from pathlib import Path
import time


def prompt_for(i):
    return ("Write a detailed 300-word technical explanation of how a GPU "
            "executes parallel computations, including memory, threads, and "
            "synchronization. Use complete sentences and several paragraphs. "
            f"Example number {i}.")


async def run(args):
    import httpx
    limits=httpx.Limits(max_connections=args.concurrency,
                       max_keepalive_connections=args.concurrency)
    async with httpx.AsyncClient(base_url=args.base_url,timeout=args.timeout,
                                 limits=limits,trust_env=False) as client:
        async def metrics():
            r=await client.get("/metrics")
            r.raise_for_status()
            return r.json()
        before=await metrics()
        if any(before.get(k)!=0 for k in ("accepted","completed","outstanding_requests")):
            raise RuntimeError("Expected a fresh server for fixed workload")
        sem=asyncio.Semaphore(args.concurrency)
        start=time.perf_counter()
        async def request(i):
            arrival=i*args.interval
            await asyncio.sleep(max(0,start+arrival-time.perf_counter()))
            async with sem:
                sent=time.perf_counter()
                body={"model":args.model,"messages":[{"role":"user","content":prompt_for(i)}],
                      "temperature":0,"max_tokens":args.cap,"stream":True,
                      "stream_options":{"include_usage":True}}
                first=None
                usage=None
                finish=None
                done=False
                async with client.stream("POST","/v1/chat/completions",json=body) as r:
                    r.raise_for_status()
                    async for line in r.aiter_lines():
                        if not line.startswith("data:"):
                            continue
                        payload=line[5:].strip()
                        if payload=="[DONE]":
                            done=True
                            break
                        obj=json.loads(payload)
                        if "error" in obj:
                            raise RuntimeError(obj["error"])
                        if obj.get("usage") is not None:
                            usage=obj["usage"]
                        for choice in obj.get("choices",[]):
                            if choice.get("delta",{}).get("content") and first is None:
                                first=time.perf_counter()-sent
                            reason=choice.get("finish_reason")
                            if reason:
                                finish=reason
                if not done or first is None or usage is None or finish is None:
                    raise RuntimeError(f"Incomplete SSE response for request {i}")
                return dict(index=i,limit=args.cap,tokens=usage["completion_tokens"],
                    prompt_tokens=usage.get("prompt_tokens"),finish_reason=finish,
                    ttft_s=first,completion_s=time.perf_counter()-sent,
                    queue_s=max(0,sent-start-arrival))
        results=await asyncio.gather(*(request(i) for i in range(args.requests)),
                                     return_exceptions=True)
        elapsed=time.perf_counter()-start
        good=[r for r in results if isinstance(r,dict)]
        failures=[{"index":i,"error":repr(r)} for i,r in enumerate(results) if not isinstance(r,dict)]
        for _ in range(100):
            after=await metrics()
            if after["outstanding_requests"]==0:
                break
            await asyncio.sleep(.1)
        result=dict(requested=args.requests,cap=args.cap,elapsed_s=elapsed,
                    before=before,after=after,requests=good,failures=failures)
        Path(args.result).write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf-8")
        actual=sum(r["tokens"] for r in good)
        print(f"Successful: {len(good)}/{args.requests} | Elapsed: {elapsed:.3f}s",flush=True)
        print(f"Actual output tokens: {actual}/{args.requests*args.cap}",flush=True)
        print(f"Aggregate TPS: {actual/elapsed:.2f}",flush=True)
        if failures:
            print(json.dumps(failures),flush=True)
            raise SystemExit(1)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-url",default="http://127.0.0.1:8000")
    p.add_argument("--model",default="qwen2.5-0.5b")
    p.add_argument("--requests",type=int,default=128)
    p.add_argument("--cap",type=int,default=32)
    p.add_argument("--concurrency",type=int,default=32)
    p.add_argument("--interval",type=float,default=.06)
    p.add_argument("--timeout",type=float,default=200)
    p.add_argument("--result",required=True)
    a=p.parse_args()
    if min(a.requests,a.cap,a.concurrency)<=0 or a.interval<0 or a.timeout<=0:
        p.error("Invalid workload")
    asyncio.run(run(a))


if __name__=="__main__":
    main()
