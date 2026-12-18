
import torch
import torch.nn.functional as F

from isocline_infer.models.weight_loader import load_model

from isocline_infer.models.tokenizer import Tokenizer

from isocline_infer.engine.executor import ModelExecutor

from isocline_infer.engine.paged_executor import (
    PagedModelExecutor
)


@torch.inference_mode()
def test_pretrained_paged():

    path = "models/qwen-0.5b"

    model = load_model(path)

    tokenizer = Tokenizer(path)

    dynamic = ModelExecutor(model)

    paged = PagedModelExecutor(
        model,
        num_blocks=128,
        block_size=16
    )

    def compare(actual, expected):

        a = actual.float().flatten()

        b = expected.float().flatten()

        mae = (
            a - b
        ).abs().mean().item()

        cosine = F.cosine_similarity(
            a, b, dim=0
        ).item()

        print(
            f"MAE={mae:.6f} | "
            f"Cosine={cosine:.6f}"
        )

        assert torch.isfinite(a).all()

        assert mae < 0.15

        assert cosine > 0.999

    states = []

    for name, text in [

        ("A", "Explain GPU inference."),

        ("B", "Explain machine learning.")
    ]:

        tokens = tokenizer.encode_chat([
            {
                "role": "user",
                "content": text
            }
        ])

        input_ids = torch.tensor(
            [tokens],
            device="cuda",
            dtype=torch.long
        )

        state = paged.create_request(name)

        expected, dynamic_cache = (
            dynamic.prefill(input_ids)
        )

        actual = paged.prefill(
            state,
            input_ids
        )

        compare(actual, expected)

        states.append(
            [state, dynamic_cache, expected]
        )

    for _ in range(16):

        for record in states:

            state, dynamic_cache, logits = record

            # Feed exactly the same token into
            # both execution implementations.
            token = logits[:, -1].argmax(
                dim=-1,
                keepdim=True
            )

            expected, dynamic_cache = (
                dynamic.decode(
                    token,
                    dynamic_cache
                )
            )

            actual = paged.decode(
                state,
                token
            )

            compare(actual, expected)

            assert state.length == (
                dynamic_cache.seq_len
            )

            record[1] = dynamic_cache
            record[2] = expected

    for state, _, _ in states:

        paged.release_request(state)

    assert paged.cache.allocator.num_free == 128
