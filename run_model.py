
import torch

from isocline_infer.config import ModelConfig

from isocline_infer.models.qwen import QwenForCausalLM


def main():

    torch.manual_seed(42)

    config = ModelConfig.from_pretrained(
        "models/qwen-0.5b"
    )

    print("Creating Isocline Infer model...")

    # Construct directly in FP16 on GPU.
    # Avoid unnecessary FP32 copies.

    previous_dtype = torch.get_default_dtype()

    try:

        torch.set_default_dtype(torch.float16)

        with torch.device("cuda"):
            model = QwenForCausalLM(config)

    finally:

        torch.set_default_dtype(previous_dtype)

    model.eval()

    total_params = sum(
        p.numel()
        for p in model.parameters()
    )

    model_memory = sum(
        p.numel() * p.element_size()
        for p in model.parameters()
    )

    print(f"Parameters: {total_params:,}")

    print(
        f"Model weights: "
        f"{model_memory / 1024**2:.2f} MiB"
    )

    input_ids = torch.randint(
        0,
        config.vocab_size,
        (1, 128),
        device="cuda"
    )

    with torch.inference_mode():

        for _ in range(5):

            model(
                input_ids,
                last_token_only=True
            )

        torch.cuda.synchronize()

        torch.cuda.reset_peak_memory_stats()

        start = torch.cuda.Event(
            enable_timing=True
        )

        end = torch.cuda.Event(
            enable_timing=True
        )

        start.record()

        logits = model(
            input_ids,
            last_token_only=True
        )

        end.record()

        torch.cuda.synchronize()

        print("Input shape:", input_ids.shape)

        print("Logits shape:", logits.shape)

        print(
            "Forward latency:",
            start.elapsed_time(end),
            "ms"
        )

        print(
            "Peak GPU memory:",
            torch.cuda.max_memory_allocated()
            / 1024**2,
            "MiB"
        )

        print(
            "Next token ID:",
            logits.argmax(dim=-1).item()
        )


if __name__ == "__main__":
    main()
