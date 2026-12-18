"""Deterministic staggered HTTP requests; compare exact and padded graph modes."""
import argparse
import asyncio
import json
import random
import statistics
import time

import httpx


def percentile(values, p):
    return sorted(values)[max(0, __import__('math').ceil(len(values)*p)-1)]


async def run(args):
    rng = random.Random(args.seed)
    workload = [(i, i*args.interval, rng.choice([32, 64, 128, 256]))
                for i in range(args.requests)]
    limits = httpx.Limits(max_connections=args.concurrency, max_keepalive_connections=args.concurrency)
    async with httpx.AsyncClient(base_url=args.base_url, timeout=args.timeout, limits=limits) as client:
        async def metrics():
            response = await client.get('/metrics')
            response.raise_for_status()
            return response.json()
        before = await metrics()
        assert before['outstanding_requests'] == 0, 'Start with an idle server'
        sem = asyncio.Semaphore(args.concurrency)
        start = time.perf_counter()

        async def request(i, arrival, limit):
            await asyncio.sleep(max(0, start + arrival - time.perf_counter()))
            async with sem:
                sent = time.perf_counter()
                body = {'model': args.model, 'messages': [{'role':'user','content':f'Explain GPUs. Example {i}.'}],
                        'temperature':0, 'max_tokens':limit, 'stream':True, 'stream_options':{'include_usage':True}}
                first = None
                tokens = None
                finish = None
                done = False
                async with client.stream('POST','/v1/chat/completions',json=body) as response:
                    response.raise_for_status()
                    async for line in response.aiter_lines():
                        if not line.startswith('data:'):
                            continue
                        payload = line[5:].strip()
                        if payload == '[DONE]':
                            done = True
                            break
                        obj = json.loads(payload)
                        if 'error' in obj:
                            raise RuntimeError(obj['error'])
                        if obj.get('usage'):
                            tokens = obj['usage']['completion_tokens']
                        for choice in obj.get('choices', []):
                            if choice.get('delta', {}).get('content') and first is None:
                                first = time.perf_counter()-sent
                            finish = choice.get('finish_reason') or finish
                if not done or tokens is None or first is None or finish is None:
                    raise RuntimeError(f'Incomplete response {i}')
                return tokens, first, time.perf_counter()-sent, sent-start-arrival

        results = await asyncio.gather(*(request(*item) for item in workload), return_exceptions=True)
        elapsed = time.perf_counter()-start
        failures = [repr(r) for r in results if isinstance(r, BaseException)]
        good = [r for r in results if not isinstance(r, BaseException)]
        for _ in range(100):
            after = await metrics()
            if after['outstanding_requests'] == 0:
                break
            await asyncio.sleep(.1)
        print(f'Successful: {len(good)}/{len(results)} | Elapsed: {elapsed:.3f}s')
        if good:
            print(f'Aggregate TPS: {sum(r[0] for r in good)/elapsed:.2f}')
            for name, col in [('TTFT proxy',1),('Completion latency',2),('Client queue delay',3)]:
                values = [r[col] for r in good]
                print(f'{name}: p50={statistics.median(values):.3f}s p95={percentile(values,.95):.3f}s')
        kv = after['scheduler']['kv']; prefix = after['scheduler']['prefix']
        graph = kv.get("decode_graphs")
        old = before.get("scheduler", {}).get("kv", {}).get("decode_graphs")

        if graph is None or old is None:
            print("\nWARNING: decode_graphs metrics unavailable.")
            print(f"Current KV metric keys: {list(kv.keys())}")
            print("Skipping CUDA Graph statistics.")
            return
        delta = {k:graph.get(k,0)-old.get(k,0) for k in ('captures','replays','fallbacks','padded_replays','real_rows','padding_rows')}
        print('Graph delta:',json.dumps(delta))
        total = delta['replays']+delta['fallbacks']
        if total:
            print(f'Graph coverage: {delta["replays"]/total:.2%}')
        print('Final metrics:',json.dumps(after,indent=2))
        idle = (after['outstanding_requests']==0 and kv['active_requests']==0 and kv['request_block_references']==0
                and kv['free_blocks']+kv['used_physical_blocks']==args.blocks
                and kv['used_physical_blocks']==prefix['cached_blocks']==prefix['evictable_blocks'])
        print('Idle ownership invariants:',idle)
        for failure in failures: print(failure)
        if failures or not idle or after['fatal_error'] or after['completed']-before['completed']!=args.requests:
            raise SystemExit(1)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base-url',default='http://127.0.0.1:8000')
    p.add_argument('--model',default='qwen2.5-0.5b')
    p.add_argument('--requests',type=int,default=64)
    p.add_argument('--concurrency',type=int,default=32)
    p.add_argument('--interval',type=float,default=.12)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--timeout',type=float,default=200)
    p.add_argument('--blocks',type=int,default=1024)
    args = p.parse_args()
    if args.requests<1 or args.concurrency<1 or args.interval<0:
        p.error('Invalid workload')
    asyncio.run(run(args))
