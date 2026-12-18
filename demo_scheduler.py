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


def main():

    path = "models/qwen-0.5b"

    model = load_model(path)

    tokenizer = Tokenizer(path)

    executor = BatchedModelExecutor(
        model,
        num_blocks=512,
        block_size=16
    )

    scheduler = ContinuousBatchingScheduler(

        executor,

        tokenizer,

        SchedulerConfig(

            max_running_requests=4,

            max_batched_tokens=256,

            prefill_chunk_size=64,

            enable_prefix_cache=True
        )
    )

    questions = [

        "What is machine learning?",

        "Explain CUDA.",

        "Write a Python function to add two numbers.",

        "Explain GPU memory.",

        "What is retrieval-augmented generation?",

        "What is a transformer?",

        "Explain continuous batching.",

        "Explain the KV cache."
    ]

    def submit(i):

        tokens = tokenizer.encode_chat([

            {
                "role": "system",
                "content": "You are a helpful technical assistant."
            },

            {
                "role": "user",
                "content": questions[i]
            }
        ])

        scheduler.submit(

            InferenceRequest(

                request_id=f"request-{i}",

                prompt_tokens=tokens,

                max_new_tokens=32 + i * 4
            )
        )

    start = time.perf_counter()

    for i in range(4):

        submit(i)

    iteration = 0

    next_request = 4

    while scheduler.has_work:

        # Simulate new arrivals while other
        # requests are still generating.
        if (
            iteration % 5 == 0
            and next_request < len(questions)
        ):

            submit(next_request)

            next_request += 1

        events = scheduler.step()

        print(
            f"Iteration={iteration:3d} | "
            f"Running={len(scheduler.running)} | "
            f"Waiting={len(scheduler.waiting)} | "
            f"Output events={len(events)} | "
            f"Used blocks="
            f"{executor.cache.allocator.num_used}"
        )

        iteration += 1

        # Ensure all planned arrivals are submitted
        # even if the active workload finishes early.
        if (
            not scheduler.has_work
            and next_request < len(questions)
        ):

            submit(next_request)

            next_request += 1

    elapsed = time.perf_counter() - start

    for r in scheduler.finished.values():

        print("\n" + "=" * 40)

        print(r.request_id)

        print(
            tokenizer.decode(r.output_tokens)
        )

        print(r.metrics())

    print("\nScheduler statistics:")

    print(scheduler.stats())

    print("\nAggregate generation throughput:")

    print(
        scheduler.total_generated_tokens / elapsed,
        "tok/s"
    )

    print("\nMemory statistics:")

    print(executor.memory_stats())

    executor.clear_prefix_cache()

    assert executor.cache.allocator.num_free == 512


if __name__ == "__main__":
    main()