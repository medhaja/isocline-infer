
import pytest
import torch

from isocline_infer.config import ModelConfig

from isocline_infer.models.qwen import (
    QwenForCausalLM
)

from isocline_infer.engine.paged_executor import (
    PagedModelExecutor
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


def ids(values):

    return torch.tensor(
        [values],
        device="cuda",
        dtype=torch.long
    )


@torch.inference_mode()
def test_prefill_parity(model):

    executor = PagedModelExecutor(
        model,
        num_blocks=16,
        block_size=4
    )

    state = executor.create_request("A")

    prompt = ids([1, 2, 3, 4, 5])

    expected = model(
        prompt,
        last_token_only=True
    )

    actual = executor.prefill(
        state,
        prompt
    )

    torch.testing.assert_close(
        actual,
        expected,
        atol=1e-4,
        rtol=1e-4
    )

    assert state.length == 5
    assert state.num_blocks == 2


@torch.inference_mode()
def test_interleaved_requests(model):

    executor = PagedModelExecutor(
        model,
        num_blocks=16,
        block_size=4
    )

    a = executor.create_request("A")
    b = executor.create_request("B")

    history_a = [1, 2, 3, 4]

    history_b = [11, 12, 13, 14]

    executor.prefill(a, ids(history_a))

    executor.prefill(b, ids(history_b))

    for token_a, token_b in [
        (5, 15),
        (6, 16),
        (7, 17),
        (8, 18),
        (9, 19)
    ]:

        history_a.append(token_a)

        actual_a = executor.decode(
            a, ids([token_a])
        )

        expected_a = model(
            ids(history_a),
            last_token_only=True
        )

        torch.testing.assert_close(
            actual_a,
            expected_a,
            atol=1e-4,
            rtol=1e-4
        )

        history_b.append(token_b)

        actual_b = executor.decode(
            b, ids([token_b])
        )

        expected_b = model(
            ids(history_b),
            last_token_only=True
        )

        torch.testing.assert_close(
            actual_b,
            expected_b,
            atol=1e-4,
            rtol=1e-4
        )

    assert a.block_table == [0, 2, 4]

    assert b.block_table == [1, 3, 5]

    assert set(a.block_table).isdisjoint(
        b.block_table
    )

    executor.release_request(a)
    executor.release_request(b)

    assert executor.cache.allocator.num_free == 16


@torch.inference_mode()
def test_reuse_after_release(model):

    executor = PagedModelExecutor(
        model,
        num_blocks=2,
        block_size=4
    )

    a = executor.create_request("A")

    executor.prefill(
        a,
        ids([1, 2, 3, 4, 5, 6])
    )

    executor.release_request(a)

    b = executor.create_request("B")

    prompt = ids([71, 72, 73])

    executor.prefill(b, prompt)

    actual = executor.decode(
        b,
        ids([74])
    )

    expected = model(
        ids([71, 72, 73, 74]),
        last_token_only=True
    )

    torch.testing.assert_close(
        actual,
        expected,
        atol=1e-4,
        rtol=1e-4
    )

    executor.release_request(b)

    assert executor.cache.allocator.num_free == 2


def test_invalid_decode(model):

    executor = PagedModelExecutor(
        model,
        num_blocks=4,
        block_size=4
    )

    state = executor.create_request("A")

    with pytest.raises(RuntimeError):

        executor.decode(
            state,
            ids([1])
        )
