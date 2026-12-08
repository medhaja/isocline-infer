"""Sequential cold/warm HTTP prefix-cache smoke test. Standard library only."""
import argparse
import json
import statistics
import time
import urllib.request
import uuid


def get_metrics(base):
    with urllib.request.urlopen(base + '/metrics', timeout=10) as response:
        return json.load(response)


def idle_metrics(base, completed):
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        m = get_metrics(base)
        if m['completed'] >= completed and m['outstanding_requests'] == 0 and m['scheduler']['running'] == 0 and m['scheduler']['waiting'] == 0 and m['scheduler']['kv']['active_requests'] == 0:
            # Worker publishes the scheduler snapshot after resolving results.
            if m['scheduler']['generated_tokens'] == m['generated_tokens']:
                return m
        time.sleep(.05)
    raise RuntimeError('Worker did not reach idle state')


def request(base, model, prompt):
    body = dict(model=model, prompt=prompt, max_tokens=8, temperature=0, top_p=1, stream=True)
    req = urllib.request.Request(base + '/v1/completions', data=json.dumps(body).encode(), headers={'Content-Type':'application/json'})
    start = time.perf_counter()
    first = None
    chunks = []
    done = False
    finish = None
    with urllib.request.urlopen(req, timeout=90) as response:
        for raw in response:
            line = raw.decode('utf-8').strip()
            if not line.startswith('data:'):
                continue
            payload = line[5:].strip()
            if payload == '[DONE]':
                done = True
                break
            event = json.loads(payload)
            if 'error' in event:
                raise RuntimeError(event['error'])
            for choice in event.get('choices', []):
                value = choice.get('text') or ''
                if value:
                    if first is None:
                        first = time.perf_counter() - start
                    chunks.append(value)
                if choice.get('finish_reason') is not None:
                    finish = choice['finish_reason']
    if not done or first is None or finish is None:
        raise RuntimeError('Incomplete SSE response or no visible text')
    return first, time.perf_counter() - start, ''.join(chunks), finish


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-url', default='http://127.0.0.1:8000')
    parser.add_argument('--model', default='qwen2.5-0.5b')
    parser.add_argument('--rounds', type=int, default=5)
    parser.add_argument('--expect-cache', choices=['on','off'], default='on')
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error('--rounds must be positive')
    base = args.base_url.rstrip('/')
    # Warm runtime using a distinct prompt before collecting measurements.
    request(base, args.model, 'Runtime warmup: describe a tree in one sentence.')
    cold_times, warm_times = [], []
    for i in range(args.rounds):
        before = get_metrics(base)
        before = idle_metrics(base, before['completed'])
        # Unique early text makes each round a fresh prefix with high probability.
        prompt = uuid.uuid4().hex + '\n' + ('A GPU processes many operations in parallel. Memory bandwidth and scheduling affect inference throughput. ' * 32) + '\nExplain GPU inference in one short sentence:'
        cold = request(base, args.model, prompt)
        mid = idle_metrics(base, before['completed'] + 1)
        warm = request(base, args.model, prompt)
        after = idle_metrics(base, mid['completed'] + 1)
        p0,p1,p2 = [m['scheduler']['prefix'] for m in (before,mid,after)]
        cold_reuse = p1['reused_tokens'] - p0['reused_tokens']
        warm_reuse = p2['reused_tokens'] - p1['reused_tokens']
        warm_hits = p2['hit_requests'] - p1['hit_requests']
        parity = cold[2:] == warm[2:]
        print(f'Round {i+1}: cold TTFT={cold[0]*1000:.1f}ms warm TTFT={warm[0]*1000:.1f}ms | cold total={cold[1]:.3f}s warm total={warm[1]:.3f}s | cold reused={cold_reuse} warm reused={warm_reuse} warm hits={warm_hits} | output parity={parity}', flush=True)
        if args.expect_cache == 'on' and (warm_reuse <= 0 or warm_hits != 1):
            raise AssertionError('Expected warm prefix hit')
        if args.expect_cache == 'off' and (warm_reuse or cold_reuse or warm_hits):
            raise AssertionError('Unexpected prefix hit with cache disabled')
        if not parity:
            raise AssertionError('Cold/warm text or finish reason differs; investigate numerical parity')
        kv = after['scheduler']['kv']
        if kv['active_requests'] or kv['request_block_references']:
            raise AssertionError('Active request ownership remained after completion')
        if kv['used_physical_blocks'] != p2['cached_blocks'] or p2['evictable_blocks'] != p2['cached_blocks']:
            raise AssertionError('Unexpected idle KV block ownership')
        cold_times.append(cold[0]); warm_times.append(warm[0])
    c,w = statistics.median(cold_times), statistics.median(warm_times)
    print(f'Median cold TTFT: {c*1000:.1f}ms | Median warm TTFT: {w*1000:.1f}ms | Speedup: {c/w:.2f}x')
    print('PREFIX HTTP SMOKE TEST PASSED')
    print(json.dumps(after['scheduler']['prefix'], indent=2))


if __name__ == '__main__':
    main()
