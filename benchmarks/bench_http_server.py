import asyncio
import csv
import math
import statistics
import time

from openai import AsyncOpenAI, APIStatusError


BASE_URL = "http://127.0.0.1:8000/v1"

MODEL = "qwen2.5-0.5b"

CONCURRENCY_LEVELS = [1, 2, 4, 8]

NUM_REQUESTS = 8

MAX_OUTPUT_TOKENS = 16

TRIALS = 1


def percentile(values, p):

    if not values:
        return None

    values = sorted(values)

    index = max(
        0,
        math.ceil(p * len(values)) - 1
    )

    return values[index]


def build_workload():

    topics = [
        "machine learning",
        "CUDA",
        "GPU memory",
        "transformers",
        "KV caching",
        "continuous batching",
        "prefix caching",
        "Python programming"
    ]

    return [

        (
            f"Explain {topics[i % len(topics)]} "
            f"using at least five sentences. "
            f"Example number {i}."
        )

        for i in range(NUM_REQUESTS)
    ]


async def execute_request(
    client,
    prompt,
    semaphore
):

    queued_at = time.perf_counter()

    async with semaphore:

        start = time.perf_counter()

        first_text_time = None

        last_text_time = None

        chunk_times = []

        output_tokens = None

        prompt_tokens = None

        finish_reason = None

        response_chars = 0

        try:

            stream = await client.chat.completions.create(

                model=MODEL,

                messages=[
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],

                temperature=0,

                max_tokens=MAX_OUTPUT_TOKENS,

                stream=True,

                stream_options={
                    "include_usage": True
                }
            )

            async with stream:

                async for chunk in stream:

                    now = time.perf_counter()

                    if chunk.choices:

                        choice = chunk.choices[0]

                        delta = (
                            choice.delta.content
                            or ""
                        )

                        if delta:

                            if first_text_time is None:

                                first_text_time = now

                            last_text_time = now

                            chunk_times.append(now)

                            response_chars += len(delta)

                        if choice.finish_reason:

                            finish_reason = (
                                choice.finish_reason
                            )

                    if chunk.usage:

                        output_tokens = (
                            chunk.usage.completion_tokens
                        )

                        prompt_tokens = (
                            chunk.usage.prompt_tokens
                        )

            end = time.perf_counter()

            if (
                output_tokens is None
                or finish_reason is None
            ):

                raise RuntimeError(
                    "Incomplete streaming response"
                )

            chunk_gaps = [

                (b - a) * 1000

                for a, b in zip(
                    chunk_times,
                    chunk_times[1:]
                )
            ]

            return {

                "ok": True,

                "client_queue_ms": (
                    start - queued_at
                ) * 1000,

                "ttft_ms": (
                    (first_text_time - start) * 1000
                    if first_text_time is not None
                    else None
                ),

                "latency_ms": (
                    end - start
                ) * 1000,

                "workload_latency_ms": (
                    end - queued_at
                ) * 1000,

                "post_first_text_ms": (
                    (last_text_time - first_text_time) * 1000
                    if first_text_time is not None
                    else None
                ),

                "output_tokens": output_tokens,

                "prompt_tokens": prompt_tokens,

                "response_chars": response_chars,

                "finish_reason": finish_reason,

                "chunk_gaps_ms": chunk_gaps
            }

        except APIStatusError as exc:

            return {
                "ok": False,
                "status_code": exc.status_code,
                "error": str(exc)
            }

        except Exception as exc:

            return {
                "ok": False,
                "status_code": None,
                "error": str(exc)
            }


async def benchmark(
    client,
    workload,
    concurrency
):

    semaphore = asyncio.Semaphore(
        concurrency
    )

    start = time.perf_counter()

    results = await asyncio.gather(*[

        execute_request(
            client,
            prompt,
            semaphore
        )

        for prompt in workload
    ])

    elapsed = time.perf_counter() - start

    successful = [
        r for r in results if r["ok"]
    ]

    failed = [
        r for r in results if not r["ok"]
    ]

    output_tokens = sum(
        r["output_tokens"]
        for r in successful
    )

    ttft = [
        r["ttft_ms"]
        for r in successful
        if r["ttft_ms"] is not None
    ]

    latencies = [
        r["latency_ms"]
        for r in successful
    ]

    chunk_gaps = [
        gap
        for r in successful
        for gap in r["chunk_gaps_ms"]
    ]

    if failed:

        print("\nRequest failures:")

        for failure in failed[:5]:

            print(failure)

    return {

        "concurrency": concurrency,

        "requests": len(workload),

        "successful": len(successful),

        "failed": len(failed),

        "http_429": sum(
            r["status_code"] == 429
            for r in failed
        ),

        "output_tokens": output_tokens,

        "elapsed_seconds": elapsed,

        "aggregate_output_tps": (
            output_tokens / elapsed
        ),

        "requests_per_second": (
            len(successful) / elapsed
        ),

        "ttft_p50_ms": percentile(ttft, 0.5),

        "ttft_p95_ms": percentile(ttft, 0.95),

        "latency_p95_ms": percentile(
            latencies,
            0.95
        ),

        "chunk_gap_p50_ms": percentile(
            chunk_gaps,
            0.50
        ),

        "chunk_gap_p95_ms": percentile(
            chunk_gaps,
            0.95
        )
    }


async def main():

    workload = build_workload()

    rows = []

    async with AsyncOpenAI(

        base_url=BASE_URL,

        api_key="isocline_infer",

        timeout=180,

        max_retries=0

    ) as client:

        # Untimed warm-up.
        warmup = await execute_request(
            client,
            workload[0],
            asyncio.Semaphore(1)
        )

        if not warmup["ok"]:

            raise RuntimeError(
                f"Warmup failed: {warmup}"
            )

        for concurrency in CONCURRENCY_LEVELS:

            trials = []

            for trial in range(TRIALS):

                result = await benchmark(

                    client,

                    workload,

                    concurrency
                )

                trials.append(result)

                print(

                    f"Concurrency={concurrency} | "

                    f"Trial={trial + 1} | "

                    f"TPS={result['aggregate_output_tps']:.2f} | "

                    f"Success={result['successful']} | "

                    f"Failed={result['failed']}",

                    flush=True
                )

            median_result = {}

            for key in trials[0]:

                values = [
                    row[key]
                    for row in trials
                    if row[key] is not None
                ]

                median_result[key] = (
                    statistics.median(values)
                    if values
                    else None
                )

            rows.append(median_result)

            print("\nMedian results:")

            for key, value in median_result.items():

                print(f"{key}: {value}")

    with open(
        "http_server_results.csv",
        "w",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()

        writer.writerows(rows)


if __name__ == "__main__":

    asyncio.run(main())