import torch
import torch.nn.functional as F

from isocline_infer.models.weight_loader import load_model
from isocline_infer.models.tokenizer import Tokenizer
from isocline_infer.engine.prefix_executor import PrefixModelExecutor


def compare(actual, expected):

    a = actual.float().flatten()
    b = expected.float().flatten()

    mae = (a - b).abs().mean().item()

    cosine = F.cosine_similarity(
        a, b, dim=0
    ).item()

    print(
        f"MAE={mae:.6f} | "
        f"Cosine={cosine:.6f} | "
        f"Top-1 match={a.argmax().item() == b.argmax().item()}"
    )

    assert torch.isfinite(a).all()
    assert mae < 0.15
    assert cosine > 0.999


@torch.inference_mode()
def test_pretrained_prefix():

    path = "models/qwen-0.5b"

    model = load_model(path)

    tokenizer = Tokenizer(path)

    executor = PrefixModelExecutor(
        model,
        num_blocks=256,
        block_size=16
    )

    base = tokenizer.encode(
        "GPU inference requires efficient memory management. "
    )

    prefix = (
        base * (512 // len(base) + 1)
    )[:512]

    suffix_a = tokenizer.encode(
        "Explain CUDA."
    )

    suffix_b = tokenizer.encode(
        "Explain memory bandwidth."
    )

    def ids(tokens):

        return torch.tensor(
            [tokens],
            device="cuda",
            dtype=torch.long
        )

    a = executor.create_request("A")

    executor.prefill(
        a,
        ids(prefix + suffix_a)
    )

    executor.release_request(a)

    b = executor.create_request("B")

    prompt_b = prefix + suffix_b

    actual = executor.prefill(
        b,
        ids(prompt_b)
    )

    assert executor.last_hit_tokens >= 512

    expected = model(
        ids(prompt_b),
        last_token_only=True
    )

    compare(actual, expected)

    history = prompt_b.copy()

    for _ in range(8):

        token = expected[:, -1].argmax(
            dim=-1,
            keepdim=True
        )

        history.append(token.item())

        actual = executor.decode(b, token)

        expected = model(
            ids(history),
            last_token_only=True
        )

        compare(actual, expected)

    executor.release_request(b)

    executor.clear_prefix_cache()

    assert executor.cache.allocator.num_free == 256