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


def benchmark(model, tokenizer, blocks):

    executor = BatchedModelExecutor(
        model,
        num_blocks=blocks,
        block_size=16
    )

    scheduler = ContinuousBatchingScheduler(

        executor,

        tokenizer,

        SchedulerConfig(

            max_running_requests=4,

            max_batched_tokens=128,

            prefill_chunk_size=64,

            enable_prefix_cache=False,

            enable_preemption=True
        )
    )

    start = time.perf_counter()

    for i in range(4):

        scheduler.submit(

            InferenceRequest(

                request_id=str(i),

                prompt_tokens=[100 + i] * 128,

                max_new_tokens=32,

                ignore_eos=True
            )
        )

    scheduler.run_until_complete(
        max_steps=10000
    )

    elapsed = time.perf_counter() - start

    computed = executor.computed_tokens

    expected = 4 * (128 + 32 - 1)

    print(f"\nPhysical blocks: {blocks}")

    print("Pool token capacity:", blocks * 16)

    print(
        "Aggregate output TPS:",
        scheduler.total_generated_tokens / elapsed
    )

    print(
        "Preemptions:",
        scheduler.total_preemptions
    )

    print("Computed token positions:", computed)

    print("Minimum required positions:", expected)

    print(
        "Recomputed positions:",
        computed - expected
    )

    print(
        "Compute amplification:",
        computed / expected
    )

    assert scheduler.total_generated_tokens == 128

    assert executor.cache.allocator.num_free == blocks


def main():

    model = load_model("models/qwen-0.5b")

    tokenizer = Tokenizer("models/qwen-0.5b")

    for blocks in [64, 40, 32, 24, 16]:

        benchmark(
            model,
            tokenizer,
            blocks
        )


if __name__ == "__main__":
    main()