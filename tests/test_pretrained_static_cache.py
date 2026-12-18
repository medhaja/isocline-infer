
import torch
import torch.nn.functional as F

from isocline_infer.models.weight_loader import load_model
from isocline_infer.models.tokenizer import Tokenizer
from isocline_infer.engine.executor import ModelExecutor
from isocline_infer.engine.static_executor import StaticModelExecutor


def test_pretrained_static_cache():

    model_path = "models/qwen-0.5b"

    model = load_model(model_path)

    tokenizer = Tokenizer(model_path)

    dynamic = ModelExecutor(model)

    static = StaticModelExecutor(
        model,
        capacity=4096
    )

    ids = tokenizer.encode(
        "Efficient GPU inference requires "
        "careful memory management, "
        "parallel execution and scheduling."
    )

    ids = torch.tensor(
        [ids],
        device="cuda",
        dtype=torch.long
    )

    split = len(ids[0]) // 2

    with torch.inference_mode():

        expected, dynamic_cache = dynamic.prefill(
            ids[:, :split]
        )

        actual = static.prefill(
            ids[:, :split]
        )

        def compare(actual, expected):

            a = actual.float().flatten()

            b = expected.float().flatten()

            mae = (a - b).abs().mean().item()

            cosine = F.cosine_similarity(
                a,
                b,
                dim=0
            ).item()

            print(
                f"MAE={mae:.6f} | "
                f"Cosine={cosine:.6f} | "
                f"Top-1 agreement="
                f"{a.argmax().item() == b.argmax().item()}"
            )

            assert torch.isfinite(a).all()

            assert mae < 0.15

            assert cosine > 0.999

        compare(actual, expected)

        for pos in range(split, ids.shape[1]):

            token = ids[:, pos:pos+1]

            expected, dynamic_cache = dynamic.decode(
                token,
                dynamic_cache
            )

            actual = static.decode(token)

            compare(actual, expected)

    assert static.cache.length == ids.shape[1]

    assert static.cache.memory_mib == 48.0

    assert static.cache.used_memory_bytes == (

        dynamic_cache.memory_bytes
    )
