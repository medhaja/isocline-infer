import torch
import torch.nn.functional as F

from isocline_infer.models.weight_loader import load_model

from isocline_infer.models.tokenizer import Tokenizer

from isocline_infer.engine.batch import BatchItem

from isocline_infer.engine.batch_executor import (
    BatchedModelExecutor
)


@torch.inference_mode()
def test_pretrained_mixed_batch():

    path = "models/qwen-0.5b"

    model = load_model(path)

    tokenizer = Tokenizer(path)

    executor = BatchedModelExecutor(
        model,
        num_blocks=128,
        block_size=16
    )

    histories = [

        tokenizer.encode("Explain GPU inference."),

        tokenizer.encode("Explain machine learning."),

        tokenizer.encode("What is CUDA?")
    ]

    states = [

        executor.create_request(str(i))

        for i in range(3)
    ]

    def compare(row, history):

        ids = torch.tensor(
            [history],
            device="cuda",
            dtype=torch.long
        )

        expected = model(
            ids,
            last_token_only=True
        )[0, -1].float()

        actual = row.float()

        mae = (
            actual - expected
        ).abs().mean().item()

        cosine = F.cosine_similarity(
            actual,
            expected,
            dim=0
        ).item()

        print(
            f"MAE={mae:.6f} | "
            f"Cosine={cosine:.6f}"
        )

        assert torch.isfinite(actual).all()

        assert mae < 0.15

        assert cosine > 0.999

    try:

        # Different-length initial prefills.
        result = executor.execute_batch([

            BatchItem(state, history)

            for state, history in zip(
                states,
                histories
            )
        ])

        for i in range(3):

            compare(result[i], histories[i])

        # Two decode tokens and one multi-token
        # continuation in the same packed batch.
        new_tokens = [
            [100],
            [200, 201, 202],
            [300]
        ]

        result = executor.execute_batch([

            BatchItem(state, tokens)

            for state, tokens in zip(
                states,
                new_tokens
            )
        ])

        for i in range(3):

            histories[i].extend(new_tokens[i])

            compare(result[i], histories[i])

        assert executor.forward_calls == 2

        assert executor.max_batch_requests == 3

    finally:

        for state in states:

            if not state.closed:

                executor.release_request(state)

    assert executor.cache.allocator.num_free == 128