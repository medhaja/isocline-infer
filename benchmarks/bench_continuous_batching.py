import csv
import gc
import math
import statistics
import time

import torch

from isocline_infer.models.weight_loader import load_model

from isocline_infer.models.tokenizer import Tokenizer

from isocline_infer.engine.batch_executor import (
    BatchedModelExecutor
)

from isocline_infer.engine.scheduler import (
    ContinuousBatchingScheduler
)

from isocline_infer.engine.scheduler_config import (
    SchedulerConfig
)

from isocline_infer.engine.request import InferenceRequest


PATH = "models/qwen-0.5b"

CONCURRENCY_LEVELS = [1, 2, 4, 8, 16, 32]

NUM_REQUESTS = 32

OUTPUT_LENGTH = 32

TRIALS = 3


def percentile(values, p):

    values = sorted(values)

    if not values:
        return None

    index = max(
        0,
        math.ceil(p * len(values)) - 1
    )

    return values[index]


def build_workload(vocab_size):

    generator = torch.Generator().manual_seed(42)

    lengths = [32, 128, 256, 512]

    workload = []

    for i in range(NUM_REQUESTS):

        length = lengths[i % len(lengths)]

        tokens = torch.randint(
            0,
            vocab_size,
            (length,),
            generator=generator
        ).tolist()

        workload.append(tokens)

    return workload


def benchmark(model, tokenizer, workload, concurrency):

    executor = BatchedModelExecutor(
        model,
        num_blocks=1024,
        block_size=16
    )

    scheduler = ContinuousBatchingScheduler(

        executor,

        tokenizer,

        SchedulerConfig(

            max_running_requests=concurrency,

            max_batched_tokens=256,

            prefill_chunk_size=128,

            enable_prefix_cache=False
        )
    )

    # Untimed warm-up.
    warmup = InferenceRequest(
        request_id="warmup",
        prompt_tokens=workload[0],
        max_new_tokens=4,
        ignore_eos=True
    )

    scheduler.submit(warmup)

    scheduler.run_until_complete()

    # Fresh scheduler counters and request metadata.
    scheduler = ContinuousBatchingScheduler(
        executor,
        tokenizer,
        scheduler.config
    )

    executor.max_batch_requests = 0
    executor.max_batch_tokens = 0

    executor.forward_calls = 0
    executor.computed_tokens = 0

    torch.cuda.synchronize()

    torch.cuda.reset_peak_memory_stats()

    start = time.perf_counter()

    for i, tokens in enumerate(workload):

        scheduler.submit(

            InferenceRequest(

                request_id=str(i),

                prompt_tokens=tokens,

                max_new_tokens=OUTPUT_LENGTH,

                ignore_eos=True
            )
        )

    scheduler.run_until_complete()

    torch.cuda.synchronize()

    elapsed = time.perf_counter() - start

    metrics = [

        r.metrics()

        for r in scheduler.finished.values()
    ]

    ttft = [
        m["ttft_ms"] for m in metrics
    ]

    tpot = [
        m["tpot_ms"] for m in metrics
        if m["tpot_ms"] is not None
    ]

    latencies = [
        m["latency_ms"] for m in metrics
    ]

    total_output = scheduler.total_generated_tokens

    stats = scheduler.stats()

    result = {

        "concurrency": concurrency,

        "requests": len(workload),

        "output_tokens": total_output,

        "elapsed_seconds": elapsed,

        "aggregate_output_tps": total_output / elapsed,

        "requests_per_second": len(workload) / elapsed,

        "ttft_p50_ms": percentile(ttft, 0.50),

        "ttft_p95_ms": percentile(ttft, 0.95),

        "tpot_p50_ms": percentile(tpot, 0.50),

        "tpot_p95_ms": percentile(tpot, 0.95),

        "latency_p95_ms": percentile(latencies, 0.95),

        "mean_batch_requests": stats["mean_batch_requests"],

        "mean_batch_tokens": stats["mean_batch_tokens"],

        "max_batch_requests": stats["max_batch_requests"],

        "preemptions": stats["preemptions"],

        "model_forward_calls": executor.forward_calls,

        "peak_allocated_mib": (
            torch.cuda.max_memory_allocated() / 1024**2
        )
    }

    assert total_output == (
        len(workload) * OUTPUT_LENGTH
    )

    assert executor.cache.allocator.num_used == 0

    return result


def main():

    model = load_model(PATH)

    tokenizer = Tokenizer(PATH)

    workload = build_workload(
        model.config.vocab_size
    )

    rows = []

    for concurrency in CONCURRENCY_LEVELS:

        results = []

        for trial in range(TRIALS):

            result = benchmark(
                model,
                tokenizer,
                workload,
                concurrency
            )

            results.append(result)

            print(
                f"Concurrency={concurrency} | "
                f"Trial={trial + 1} | "
                f"Output TPS="
                f"{result['aggregate_output_tps']:.2f}",
                flush=True
            )

            gc.collect()
            torch.cuda.empty_cache()

        median_result = {

            key: statistics.median(
                row[key] for row in results
            )

            for key in results[0]
        }

        rows.append(median_result)

        print("\nMedian results:")

        for key, value in median_result.items():

            print(f"{key}: {value}")

    with open(
        "continuous_batching_results.csv",
        "w",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)

    print("\nSaved continuous_batching_results.csv")


if __name__ == "__main__":
    main()