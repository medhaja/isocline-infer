
from isocline_infer.models.weight_loader import load_model

from isocline_infer.models.tokenizer import Tokenizer

from isocline_infer.engine.graph_executor import (
    CUDAGraphExecutor
)

from isocline_infer.engine.graph_generator import (
    GraphGenerator
)

from isocline_infer.engine.graph_sampler import (
    SamplingConfig
)


MODEL_PATH = "models/qwen-0.5b"

CAPACITY = 2048


def main():

    print("Loading pretrained model...")

    model = load_model(MODEL_PATH)

    tokenizer = Tokenizer(MODEL_PATH)

    print("Capturing CUDA Graph...")

    executor = CUDAGraphExecutor(

        model,

        capacity=CAPACITY,

        sampling_config=SamplingConfig(

            temperature=0.7,

            top_k=40,

            top_p=0.9
        ),

        mode="graph_full"
    )

    generator = GraphGenerator(

        executor,

        tokenizer
    )

    print(
        f"Capture initialization: "
        f"{executor.capture_ms:.2f} ms"
    )

    print("\nIsocline Infer Graph Runtime is ready.")

    print("Commands: /exit, /clear, /stats")

    messages = [

        {

            "role": "system",

            "content": "You are a helpful assistant."

        }
    ]

    while True:

        prompt = input(
            "\nYou: "
        ).strip()

        if prompt == "/exit":
            break

        if prompt == "/clear":

            messages = messages[:1]

            print("Conversation cleared.")

            continue

        if prompt == "/stats":

            print(
                "Graph captures:",
                executor.capture_count
            )

            print(
                "KV capacity:",
                executor.capacity
            )

            print(
                "KV allocation:",
                executor.cache.memory_mib,
                "MiB"
            )

            continue

        if not prompt:
            continue

        candidate_messages = messages + [

            {
                "role": "user",
                "content": prompt
            }
        ]

        tokens = tokenizer.encode_chat(
            candidate_messages
        )

        available = (
            CAPACITY - len(tokens) + 1
        )

        if available <= 0:

            print(
                "Conversation exceeds capacity. "
                "Use /clear."
            )

            continue

        max_output = min(
            256,
            available
        )

        result = generator.generate(

            tokens,

            max_new_tokens=max_output,

            poll_interval=8
        )

        messages = candidate_messages + [

            {

                "role": "assistant",

                "content": result.text
            }
        ]

        print(
            "\nIsocline Infer:",
            result.text
        )

        print("\n--- Runtime metrics ---")

        print(
            "Prompt tokens:",
            result.prompt_tokens
        )

        print(
            "Generated tokens:",
            result.generated_tokens
        )

        print(
            f"TTFT: "
            f"{result.ttft_ms:.2f} ms"
        )

        print(
            f"TPOT: "
            f"{result.tpot_ms:.2f} ms"
        )

        print(
            f"Decode throughput: "
            f"{result.decode_tokens_per_second:.2f} tok/s"
        )

        print(
            f"Total throughput: "
            f"{result.tokens_per_second:.2f} tok/s"
        )

        print(
            "Discarded tokens:",
            result.discarded_tokens
        )

        print(
            "Graph captures:",
            executor.capture_count
        )


if __name__ == "__main__":
    main()
