
import argparse
import asyncio
import json
import time
import math

import httpx


BASE = "http://127.0.0.1:8000"

MODEL = "qwen2.5-0.5b"

CONCURRENCY_LEVELS = [1, 2, 4, 8, 16, 32]

OUTPUT_TOKENS = 8

REQUEST_TIMEOUT = 200


async def generate(
    client,
    request_index,
    streaming
):

    start = time.perf_counter()
    ttft = None

    body = {
        "model": MODEL,
        "messages": [
            {
                "role": "user",
                "content": (
                    "Explain GPUs. "
                    f"Example {request_index}."
                )
            }
        ],
        "temperature": 0,
        "max_tokens": OUTPUT_TOKENS,
        "stream": streaming
    }

    print(
        f"Request {request_index}: START",
        flush=True
    )

    try:

        async with asyncio.timeout(
            REQUEST_TIMEOUT
        ):

            if not streaming:

                response = await client.post(
                    f"{BASE}/v1/chat/completions",
                    json=body
                )

                response.raise_for_status()

                data = response.json()

                text = data["choices"][0][
                    "message"
                ]["content"]

                output_tokens = data["usage"][
                    "completion_tokens"
                ]

            else:

                parts = []

                done = False

                finish_reason = None

                output_tokens = None

                body["stream_options"] = {
                    "include_usage": True
                }

                async with client.stream(
                    "POST",
                    f"{BASE}/v1/chat/completions",
                    json=body
                ) as response:

                    response.raise_for_status()

                    print(
                        f"Request {request_index}: "
                        "HEADERS RECEIVED",
                        flush=True
                    )

                    async for line in response.aiter_lines():

                        if not line.startswith(
                            "data: "
                        ):

                            continue

                        payload = line[6:]

                        if payload == "[DONE]":

                            done = True

                            break

                        data = json.loads(
                            payload
                        )

                        if "error" in data:

                            raise RuntimeError(
                                data["error"]
                            )

                        for choice in data.get(
                            "choices",
                            []
                        ):

                            delta = choice.get(
                                "delta",
                                {}
                            )

                            content = delta.get(
                                "content"
                            )

                            if content:

                                if ttft is None:
                                    ttft = time.perf_counter() - start
                                parts.append(
                                    content
                                )

                            if choice.get(
                                "finish_reason"
                            ):

                                finish_reason = (
                                    choice["finish_reason"]
                                )

                        if data.get("usage"):

                            output_tokens = data[
                                "usage"
                            ]["completion_tokens"]

                if not done:

                    raise RuntimeError(
                        "Missing [DONE] event"
                    )

                if finish_reason is None:

                    raise RuntimeError(
                        "Missing finish reason"
                    )

                if output_tokens is None:

                    raise RuntimeError(
                        "Missing usage information"
                    )

                text = "".join(parts)

        if not isinstance(output_tokens, int) or not 1 <= output_tokens <= OUTPUT_TOKENS:
            raise RuntimeError(f"Invalid completion token count: {output_tokens}")
        elapsed = (
            time.perf_counter() - start
        )

        print(
            f"Request {request_index}: PASS | "
            f"Elapsed={elapsed:.2f}s | "
            f"Tokens={output_tokens} | "
            f"Text={text[:100]!r}",
            flush=True
        )

        return {
            "ok": True,
            "tokens": output_tokens,
            "elapsed": elapsed,
            "ttft": ttft
        }

    except Exception as exc:

        elapsed = (
            time.perf_counter() - start
        )

        print(
            f"Request {request_index}: FAIL | "
            f"Elapsed={elapsed:.2f}s | "
            f"{type(exc).__name__}: {exc}",
            flush=True
        )

        return {
            "ok": False,
            "tokens": 0,
            "elapsed": elapsed
        }


async def run_test(
    client,
    concurrency,
    streaming
):

    print(
        "\n" + "=" * 60,
        flush=True
    )

    print(
        f"Streaming={streaming} | "
        f"Concurrency={concurrency}",
        flush=True
    )

    print("=" * 60, flush=True)

    start = time.perf_counter()

    results = await asyncio.gather(*[
        generate(
            client,
            i,
            streaming
        )
        for i in range(concurrency)
    ])

    elapsed = (
        time.perf_counter() - start
    )

    successful = sum(
        r["ok"]
        for r in results
    )

    total_tokens = sum(
        r["tokens"]
        for r in results
    )

    print(
        f"\nSuccessful: "
        f"{successful}/{concurrency}"
    )

    print(
        f"Elapsed: {elapsed:.2f}s"
    )

    print(
        f"Aggregate TPS: "
        f"{total_tokens / elapsed:.2f}"
    )

    def percentile(values, p):
        values = sorted(values)
        return values[max(0, math.ceil(p * len(values)) - 1)]

    good = [r for r in results if r["ok"]]
    if good:
        latencies = [r["elapsed"] for r in good]
        print(f"Latency p50={percentile(latencies, .5):.3f}s p95={percentile(latencies, .95):.3f}s")
        ttfts = [r["ttft"] for r in good if r["ttft"] is not None]
        if ttfts:
            print(f"First visible text p50={percentile(ttfts, .5):.3f}s p95={percentile(ttfts, .95):.3f}s")

    metrics_ok = False
    try:

        response = await client.get(
            f"{BASE}/metrics",
            timeout=5
        )

        response.raise_for_status()
        metrics = response.json()
        # Worker resolves futures before publishing its final scheduler snapshot.
        for _ in range(50):
            sch = metrics["scheduler"]
            kv = sch["kv"]
            prefix = sch["prefix"]
            metrics_ok = (metrics["outstanding_requests"] == 0 and
                metrics["fatal_error"] is None and metrics["ready"] and
                sch["running"] == sch["waiting"] == kv["active_requests"] == 0 and
                kv["request_block_references"] == 0 and
                kv["used_physical_blocks"] == prefix["cached_blocks"] == prefix["evictable_blocks"] and
                kv["free_blocks"] + kv["used_physical_blocks"] == 1024)
            if metrics_ok:
                break
            await asyncio.sleep(.1)
            response = await client.get(f"{BASE}/metrics", timeout=5)
            response.raise_for_status()
            metrics = response.json()
        print(f"Idle ownership invariants: {metrics_ok}")
        print(
            "\nSERVER METRICS:"
        )

        print(
            json.dumps(
                metrics,
                indent=2
            )
        )

    except Exception as exc:

        print(
            "Metrics unavailable:",
            exc
        )

    return successful == concurrency and metrics_ok


async def main():
    global OUTPUT_TOKENS, CONCURRENCY_LEVELS, REQUEST_TIMEOUT
    parser = argparse.ArgumentParser()
    parser.add_argument("--concurrency", nargs="+", type=int, default=CONCURRENCY_LEVELS)
    parser.add_argument("--output-tokens", type=int, default=OUTPUT_TOKENS)
    parser.add_argument("--timeout", type=float, default=REQUEST_TIMEOUT)
    parser.add_argument("--repeat", type=int, default=1)
    args = parser.parse_args()
    if not all(1 <= c <= 64 for c in args.concurrency) or not 1 <= args.output_tokens <= 1024 or args.timeout <= 0 or args.repeat < 1:
        parser.error("Invalid benchmark settings")
    OUTPUT_TOKENS, CONCURRENCY_LEVELS, REQUEST_TIMEOUT = args.output_tokens, args.concurrency, args.timeout
    print(f"Output limit={OUTPUT_TOKENS}, timeout={REQUEST_TIMEOUT}, repetitions={args.repeat}")

    async with httpx.AsyncClient(
        timeout=REQUEST_TIMEOUT,
        trust_env=False,
        limits=httpx.Limits(max_connections=64, max_keepalive_connections=64)
    ) as client:

        health = await client.get(
            f"{BASE}/health"
        )

        health.raise_for_status()

        print(
            "Server health:",
            health.json()
        )

        # First isolate non-streaming execution.
        # Then test the SSE streaming path.

        for repetition in range(args.repeat):
            print(f"Round {repetition+1}/{args.repeat}")
            for streaming in [False, True]:

                for concurrency in CONCURRENCY_LEVELS:

                    passed = await run_test(
                        client,
                        concurrency,
                        streaming
                    )

                    if not passed:

                        print(
                            "\nDIAGNOSTIC ABORTED."
                        )

                        print(
                            "A concurrency failure was detected."
                        )

                        print(
                            "Inspect the server terminal."
                        )

                        raise SystemExit(1)

        print(
            "\nALL CONCURRENCY TESTS PASSED."
        )


if __name__ == "__main__":

    asyncio.run(main())
