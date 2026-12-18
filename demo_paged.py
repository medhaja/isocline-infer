
import time

from isocline_infer.models.weight_loader import load_model

from isocline_infer.models.tokenizer import Tokenizer

from isocline_infer.engine.paged_executor import (
    PagedModelExecutor
)

from isocline_infer.engine.paged_generator import (
    PagedGenerator,
    GenerationRequest
)


def main():

    path = "models/qwen-0.5b"

    model = load_model(path)

    tokenizer = Tokenizer(path)

    executor = PagedModelExecutor(

        model,

        num_blocks=256,

        block_size=16
    )

    generator = PagedGenerator(
        executor,
        tokenizer
    )

    questions = [

        "Explain machine learning in one sentence.",

        "What is CUDA?",

        "Explain the purpose of a GPU.",

        "Write a short Python function."
    ]

    requests = []

    for i, question in enumerate(
        questions
    ):

        tokens = tokenizer.encode_chat([
            {
                "role": "user",
                "content": question
            }
        ])

        requests.append(

            GenerationRequest(

                request_id=f"request-{i}",

                prompt_tokens=tokens,

                max_new_tokens=32
            )
        )

    start = time.perf_counter()

    results = generator.generate_many(
        requests
    )

    elapsed = time.perf_counter() - start

    total_tokens = sum(

        len(result["token_ids"])

        for result in results.values()
    )

    for request_id, result in results.items():

        print("\n", request_id)

        print(result["text"])

        print(
            "Finish reason:",
            result["finish_reason"]
        )

    print("\nAggregate throughput:")

    print(
        total_tokens / elapsed,
        "tok/s"
    )

    print("\nFinal memory statistics:")

    print(executor.cache.stats())


if __name__ == "__main__":
    main()
