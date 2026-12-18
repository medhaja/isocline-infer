import pytest
import torch

from isocline_infer.config import ModelConfig

from isocline_infer.models.qwen import QwenForCausalLM

from isocline_infer.engine.batch import BatchItem

from isocline_infer.engine.batch_executor import (
    BatchedModelExecutor
)

from isocline_infer.memory.block_allocator import (
    OutOfBlocksError
)


@pytest.fixture
def model():

    torch.manual_seed(42)

    config = ModelConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=512
    )

    return QwenForCausalLM(
        config
    ).cuda().eval()


@pytest.fixture
def executor(model):

    return BatchedModelExecutor(
        model,
        num_blocks=64,
        block_size=4
    )


def ids(tokens):

    return torch.tensor(
        [tokens],
        device="cuda",
        dtype=torch.long
    )


@torch.inference_mode()
def test_batched_prefill(model, executor):

    a = executor.create_request("A")
    b = executor.create_request("B")

    tokens_a = [1, 2, 3, 4, 5]
    tokens_b = [11, 12, 13]

    actual = executor.execute_batch([
        BatchItem(a, tokens_a),
        BatchItem(b, tokens_b)
    ])

    assert actual.shape == (2, 256)

    for i, tokens in enumerate(
        [tokens_a, tokens_b]
    ):

        expected = model(
            ids(tokens),
            last_token_only=True
        )[0, -1]

        torch.testing.assert_close(
            actual[i],
            expected,
            atol=1e-4,
            rtol=1e-4
        )

    assert executor.forward_calls == 1


@torch.inference_mode()
def test_batched_decode(model, executor):

    a = executor.create_request("A")
    b = executor.create_request("B")

    executor.execute_batch([
        BatchItem(a, [1, 2, 3]),
        BatchItem(b, [11, 12, 13, 14, 15])
    ])

    actual = executor.execute_batch([
        BatchItem(a, [4]),
        BatchItem(b, [16])
    ])

    for i, history in enumerate([
        [1, 2, 3, 4],
        [11, 12, 13, 14, 15, 16]
    ]):

        expected = model(
            ids(history),
            last_token_only=True
        )[0, -1]

        torch.testing.assert_close(
            actual[i],
            expected,
            atol=1e-4,
            rtol=1e-4
        )


@torch.inference_mode()
def test_mixed_prefill_decode(model, executor):

    a = executor.create_request("A")
    b = executor.create_request("B")

    executor.execute_batch([
        BatchItem(a, [1, 2, 3])
    ])

    actual = executor.execute_batch([
        BatchItem(a, [4]),
        BatchItem(b, [21, 22, 23, 24, 25])
    ])

    for i, history in enumerate([
        [1, 2, 3, 4],
        [21, 22, 23, 24, 25]
    ]):

        expected = model(
            ids(history),
            last_token_only=True
        )[0, -1]

        torch.testing.assert_close(
            actual[i],
            expected,
            atol=1e-4,
            rtol=1e-4
        )


@torch.inference_mode()
def test_chunked_prefill(model, executor):

    a = executor.create_request("A")

    tokens = list(range(17))

    actual = None

    for start in range(0, len(tokens), 4):

        actual = executor.execute_batch([
            BatchItem(
                a,
                tokens[start:start + 4]
            )
        ])

    expected = model(
        ids(tokens),
        last_token_only=True
    )[0, -1]

    torch.testing.assert_close(
        actual[0],
        expected,
        atol=1e-4,
        rtol=1e-4
    )

    assert a.length == 17


def test_duplicate_request_rejected(executor):

    a = executor.create_request("A")

    with pytest.raises(ValueError):

        executor.execute_batch([
            BatchItem(a, [1]),
            BatchItem(a, [2])
        ])


def test_atomic_capacity_check(model):

    executor = BatchedModelExecutor(
        model,
        num_blocks=2,
        block_size=4
    )

    a = executor.create_request("A")
    b = executor.create_request("B")

    with pytest.raises(OutOfBlocksError):

        executor.execute_batch([
            BatchItem(a, [1] * 5),
            BatchItem(b, [2] * 5)
        ])

    assert a.length == 0
    assert b.length == 0

    assert executor.cache.allocator.num_free == 2


def test_release_all_requests(executor):

    a = executor.create_request("A")
    b = executor.create_request("B")

    executor.execute_batch([
        BatchItem(a, [1, 2, 3]),
        BatchItem(b, [4, 5, 6])
    ])

    executor.release_request(a)
    executor.release_request(b)

    assert executor.cache.allocator.num_free == 64