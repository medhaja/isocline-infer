import statistics
import time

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


def benchmark(model, tokenizer, chunk_size):

    executor = BatchedModelExecutor(
        model,
        num_blocks=512,
        block_size=16
    )

    scheduler = ContinuousBatchingScheduler(

        executor,

        tokenizer,

        SchedulerConfig(

            max_running_requests=2,

            max_batched_tokens=2049,

            prefill_chunk_size=chunk_size,

            enable_prefix_cache=False
        )
    )

    existing = InferenceRequest(
        request_id="existing",
        prompt_tokens=[10] * 32,
        max_new_tokens=64,
        ignore_eos=True
    )

    scheduler.submit(existing)

    # Start decoding before introducing
    # the long incoming prompt.
    while len(existing.output_tokens) < 5:

        scheduler.step()

    long_request = InferenceRequest(

        request_id="long-prefill",

        prompt_tokens=[20] * 2048,

        max_new_tokens=16,

        ignore_eos=True
    )

    scheduler.submit(long_request)

    start = time.perf_counter()

    scheduler.run_until_complete()

    elapsed = time.perf_counter() - start

    gaps = [

        (b - a) * 1000

        for a, b in zip(

            existing.token_times[4:],

            existing.token_times[5:]
        )
    ]

    return {

        "chunk_size": chunk_size,

        "existing_mean_itl_ms": statistics.mean(gaps),

        "existing_max_itl_ms": max(gaps),

        "long_request_ttft_ms": (
            long_request.metrics()["ttft_ms"]
        ),

        "elapsed_seconds": elapsed
    }


def main():

    model = load_model("models/qwen-0.5b")

    tokenizer = Tokenizer("models/qwen-0.5b")

    for chunk in [2048, 512, 256, 128, 64]:

        results = [

            benchmark(
                model,
                tokenizer,
                chunk
            )

            for _ in range(3)
        ]

        print(f"\nChunk size: {chunk}")

        for key in results[0]:

            print(
                key,
                statistics.median(
                    r[key] for r in results
                )
            )


if __name__ == "__main__":
    main()