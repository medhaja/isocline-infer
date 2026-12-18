
import pytest
import torch

from isocline_infer.config import ModelConfig
from isocline_infer.models.qwen import QwenForCausalLM
from isocline_infer.engine.static_executor import StaticModelExecutor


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

    return StaticModelExecutor(
        model,
        capacity=32
    )


def tokens(values):

    return torch.tensor(
        [values],
        device="cuda",
        dtype=torch.long
    )


def test_allocation_shape(executor):

    cache = executor.cache

    expected = (2, 1, 2, 32, 16)

    assert cache.keys.shape == expected

    assert cache.values.shape == expected

    assert cache.seq_len == 0


def test_prefill(executor):

    logits = executor.prefill(
        tokens([1, 2, 3, 4])
    )

    assert logits.shape == (1, 1, 256)

    assert executor.cache.length == 4

    assert executor.cache.position.item() == 4


def test_decode_position(executor):

    executor.prefill(tokens([1, 2, 3]))

    executor.decode(tokens([4]))

    executor.decode(tokens([5]))

    assert executor.cache.length == 5

    assert executor.cache.position.item() == 5


def test_stable_memory_addresses(executor):

    cache = executor.cache

    key_ptr = cache.keys.data_ptr()

    value_ptr = cache.values.data_ptr()

    position_ptr = cache.position.data_ptr()

    executor.prefill(tokens([1, 2, 3]))

    for token in [4, 5, 6, 7]:

        executor.decode(tokens([token]))

        assert cache.keys.data_ptr() == key_ptr

        assert cache.values.data_ptr() == value_ptr

        assert cache.position.data_ptr() == position_ptr


def test_historical_kv_preserved(executor):

    executor.prefill(tokens([1, 2, 3, 4]))

    cache = executor.cache

    old_keys = cache.keys[
        :, :, :, :4, :
    ].clone()

    old_values = cache.values[
        :, :, :, :4, :
    ].clone()

    executor.decode(tokens([5]))

    torch.testing.assert_close(

        old_keys,

        cache.keys[:, :, :, :4, :],

        atol=0,

        rtol=0
    )

    torch.testing.assert_close(

        old_values,

        cache.values[:, :, :, :4, :],

        atol=0,

        rtol=0
    )


def test_static_matches_uncached(model, executor):

    ids = tokens(
        [1, 2, 3, 4, 5, 6, 7, 8]
    )

    with torch.inference_mode():

        expected = model(ids)

        actual = executor.prefill(
            ids[:, :4]
        )

        torch.testing.assert_close(

            actual,

            expected[:, 3:4],

            atol=1e-4,

            rtol=1e-4
        )

        for pos in range(4, 8):

            actual = executor.decode(
                ids[:, pos:pos+1]
            )

            torch.testing.assert_close(

                actual,

                expected[:, pos:pos+1],

                atol=1e-4,

                rtol=1e-4
            )


def test_unused_slots_are_masked(executor):

    prompt = tokens([1, 2, 3, 4])

    next_token = tokens([5])

    executor.prefill(prompt)

    expected = executor.decode(
        next_token
    ).clone()

    executor.prefill(prompt)

    # Deliberately put incorrect values into
    # unoccupied cache slots.
    executor.cache.keys[
        :, :, :, 5:, :
    ].fill_(10)

    executor.cache.values[
        :, :, :, 5:, :
    ].fill_(20)

    actual = executor.decode(next_token)

    torch.testing.assert_close(

        actual,

        expected,

        atol=1e-4,

        rtol=1e-4
    )


def test_reset_and_reuse(executor):

    executor.prefill(
        tokens([1, 2, 3, 4])
    )

    ptr = executor.cache.keys.data_ptr()

    executor.reset()

    assert executor.cache.length == 0

    assert executor.cache.position.item() == 0

    assert executor.cache.keys.data_ptr() == ptr

    assert torch.count_nonzero(
        executor.cache.keys
    ).item() == 0

    executor.prefill(
        tokens([11, 12])
    )

    assert executor.cache.length == 2


def test_capacity_limit(model):

    executor = StaticModelExecutor(
        model,
        capacity=4
    )

    executor.prefill(tokens([1, 2, 3]))

    executor.decode(tokens([4]))

    with pytest.raises(RuntimeError):

        executor.decode(tokens([5]))

    assert executor.cache.length == 4


def test_oversized_prompt(model):

    executor = StaticModelExecutor(
        model,
        capacity=4
    )

    with pytest.raises(RuntimeError):

        executor.prefill(
            tokens([1, 2, 3, 4, 5])
        )


def test_decode_before_prefill(executor):

    with pytest.raises(RuntimeError):

        executor.decode(tokens([1]))


def test_memory_accounting(executor):

    cache = executor.cache

    expected = (
        2       # Key and value
        * 2     # Layers
        * 1     # Batch
        * 2     # KV heads
        * 32    # Capacity
        * 16    # Head dimension
        * 4     # FP32
    )

    assert cache.memory_bytes == expected

    executor.prefill(tokens([1, 2, 3, 4]))

    assert cache.utilization == 4 / 32

    assert cache.used_memory_bytes == expected / 8
