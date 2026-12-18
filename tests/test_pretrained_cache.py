
import torch
import torch.nn.functional as F

from isocline_infer.models.weight_loader import load_model
from isocline_infer.models.tokenizer import Tokenizer
from isocline_infer.engine.executor import ModelExecutor


def test_pretrained_cached_logits():

    path = "models/qwen-0.5b"

    model = load_model(path)

    tokenizer = Tokenizer(path)

    executor = ModelExecutor(model)

    tokens = tokenizer.encode(
        "GPU inference engines improve "
        "performance through efficient "
        "memory management and batching."
    )

    input_ids = torch.tensor(
        [tokens],
        device="cuda"
    )

    split = len(tokens) // 2

    with torch.inference_mode():

        expected = model(input_ids)

        _, cache = executor.prefill(
            input_ids[:, :split]
        )

        for pos in range(split, len(tokens)):

            actual, cache = executor.decode(
                input_ids[:, pos:pos+1],
                cache
            )

            a = actual[0, -1].float()

            b = expected[0, pos].float()

            mae = (a - b).abs().mean().item()

            cosine = F.cosine_similarity(
                a, b, dim=0
            ).item()

            print(
                f"Position={pos} | "
                f"MAE={mae:.6f} | "
                f"Cosine={cosine:.6f} | "
                f"Top-1 match="
                f"{a.argmax().item() == b.argmax().item()}"
            )

            assert torch.isfinite(a).all()

            assert mae < 0.15

            assert cosine > 0.999

    assert cache.seq_len == len(tokens)

    expected_bytes = len(tokens) * 12 * 1024

    assert cache.memory_bytes == expected_bytes
