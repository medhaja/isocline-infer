
import torch

from isocline_infer.models.weight_loader import load_model
from isocline_infer.models.tokenizer import Tokenizer
from isocline_infer.engine.generator import Generator


def main():

    model_path = "models/qwen-0.5b"

    print("Loading Isocline Infer...")

    model = load_model(model_path)

    tokenizer = Tokenizer(model_path)

    engine = Generator(
        model,
        tokenizer
    )

    # Warm up CUDA operations.
    with torch.inference_mode():

        model(
            torch.tensor(
                [[1, 2, 3]],
                device="cuda"
            ),
            last_token_only=True
        )

    torch.cuda.synchronize()

    print("\nIsocline Infer is ready.")
    print("Type /exit to quit.")
    print("Type /clear to reset conversation.")

    messages = [
        {
            "role": "system",
            "content": "You are a helpful assistant."
        }
    ]

    while True:

        prompt = input("\nYou: ").strip()

        if prompt == "/exit":
            break

        if prompt == "/clear":

            messages = messages[:1]

            print("Conversation cleared.")

            continue

        if not prompt:
            continue

        messages.append(
            {
                "role": "user",
                "content": prompt
            }
        )

        tokens = tokenizer.encode_chat(
            messages
        )

        result = engine.generate(

            tokens,

            max_new_tokens=128,

            temperature=0.7,

            top_k=40,

            top_p=0.9,

            use_cache=True
        )

        messages.append(
            {
                "role": "assistant",
                "content": result.text
            }
        )

        print(
            "\nIsocline Infer:",
            result.text
        )

        print("\n--- Inference metrics ---")

        print(
            "Prompt tokens:",
            result.prompt_tokens
        )

        print(
            "Generated tokens:",
            result.generated_tokens
        )

        print(
            f"TTFT: {result.ttft_ms:.2f} ms"
        )

        print(
            f"TPOT: {result.tpot_ms:.2f} ms"
        )

        print(
            f"Throughput: "
            f"{result.tokens_per_second:.2f} tok/s"
        )

        print(
            f"Total latency: "
            f"{result.total_latency_ms:.2f} ms"
        )


if __name__ == "__main__":
    main()
