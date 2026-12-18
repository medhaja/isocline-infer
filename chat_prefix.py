import time
import torch

from isocline_infer.models.weight_loader import load_model
from isocline_infer.models.tokenizer import Tokenizer

from isocline_infer.engine.prefix_executor import PrefixModelExecutor

from isocline_infer.engine.graph_sampler import (
    SamplingConfig,
    graph_sample
)


PATH = "models/qwen-0.5b"


SYSTEM_PROMPT = """
You are an enterprise AI assistant.
Explain technical concepts clearly.
Use concrete examples when possible.
Be concise, accurate and helpful.
""" + (
    "\nFollow company policies and provide clear technical guidance."
    * 40
)


def main():

    model = load_model(PATH)

    tokenizer = Tokenizer(PATH)

    executor = PrefixModelExecutor(
        model,
        num_blocks=512,
        block_size=16
    )

    config = SamplingConfig(
        temperature=0.7,
        top_k=40,
        top_p=0.9
    )

    request_number = 0

    print("Isocline Infer Prefix Cache Runtime")
    print("Commands: /stats, /flush, /exit")

    while True:

        try:

            question = input("\nYou: ").strip()

        except (KeyboardInterrupt, EOFError):

            break

        if question == "/exit":
            break

        if question == "/stats":

            print(executor.prefix.stats())
            print(executor.memory_stats())

            continue

        if question == "/flush":

            executor.clear_prefix_cache()

            print("Prefix cache cleared.")

            continue

        if not question:
            continue

        tokens = tokenizer.encode_chat([

            {
                "role": "system",
                "content": SYSTEM_PROMPT
            },

            {
                "role": "user",
                "content": question
            }
        ])

        request_number += 1

        state = executor.create_request(
            f"chat-{request_number}"
        )

        generated = []

        try:

            torch.cuda.synchronize()

            start = time.perf_counter()

            input_ids = torch.tensor(
                [tokens],
                device="cuda",
                dtype=torch.long
            )

            logits = executor.prefill(
                state,
                input_ids
            )

            reused = executor.last_hit_tokens

            token = graph_sample(
                logits[:, -1],
                config
            )

            token_id = token.item()

            ttft = (
                time.perf_counter() - start
            ) * 1000

            generated.append(token_id)

            while len(generated) < 128:

                if token_id in tokenizer.stop_token_ids:
                    break

                logits = executor.decode(
                    state,
                    token
                )

                token = graph_sample(
                    logits[:, -1],
                    config
                )

                token_id = token.item()

                generated.append(token_id)

            elapsed = time.perf_counter() - start

            print(
                "\nIsocline Infer:",
                tokenizer.decode(generated)
            )

            print("\n--- Prefix metrics ---")

            print("Prompt tokens:", len(tokens))
            print("Reused tokens:", reused)
            print("Computed tokens:", len(tokens) - reused)

            print(
                f"Prefix reuse: "
                f"{100 * reused / len(tokens):.2f}%"
            )

            print(f"TTFT: {ttft:.2f} ms")

            print(
                f"Generation throughput: "
                f"{len(generated) / elapsed:.2f} tok/s"
            )

        finally:

            if not state.closed:

                executor.release_request(state)

    executor.clear_prefix_cache()


if __name__ == "__main__":
    main()