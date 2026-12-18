
import pytest
import torch

from isocline_infer.config import ModelConfig
from isocline_infer.models.qwen import QwenForCausalLM
from isocline_infer.engine.executor import ModelExecutor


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


def test_prefill_cache_shape(model):

    executor = ModelExecutor(model)

    tokens = torch.randint(
        0, 256, (1, 8),
        device="cuda"
    )

    logits, cache = executor.prefill(tokens)

    assert logits.shape == (1, 1, 256)

    assert cache.seq_len == 8

    assert len(cache.layers) == 2

    for layer in cache.layers:

        assert layer.key.shape == (1, 2, 8, 16)

        assert layer.value.shape == (1, 2, 8, 16)


def test_decode_cache_growth(model):

    executor = ModelExecutor(model)

    prompt = torch.tensor(
        [[1, 2, 3, 4]],
        device="cuda"
    )

    _, cache = executor.prefill(prompt)

    token = torch.tensor(
        [[5]],
        device="cuda"
    )

    logits, new_cache = executor.decode(
        token, cache
    )

    assert logits.shape == (1, 1, 256)

    assert new_cache.seq_len == 5

    # Original cache remains unchanged.
    assert cache.seq_len == 4


def test_prefill_matches_uncached(model):

    executor = ModelExecutor(model)

    tokens = torch.randint(
        0, 256, (1, 16),
        device="cuda"
    )

    with torch.inference_mode():

        expected = model(
            tokens,
            last_token_only=True
        )

        actual, _ = executor.prefill(tokens)

    torch.testing.assert_close(
        actual,
        expected,
        atol=1e-4,
        rtol=1e-4
    )


def test_decode_matches_uncached(model):

    executor = ModelExecutor(model)

    tokens = torch.randint(
        0, 256, (1, 16),
        device="cuda"
    )

    with torch.inference_mode():

        expected = model(tokens)

        _, cache = executor.prefill(
            tokens[:, :8]
        )

        for pos in range(8, 16):

            actual, cache = executor.decode(
                tokens[:, pos:pos+1],
                cache
            )

            torch.testing.assert_close(

                actual,

                expected[:, pos:pos+1],

                atol=1e-4,

                rtol=1e-4
            )


def test_historical_cache_unchanged(model):

    executor = ModelExecutor(model)

    tokens = torch.randint(
        0, 256, (1, 8),
        device="cuda"
    )

    _, cache = executor.prefill(tokens[:, :7])

    _, updated = executor.decode(
        tokens[:, 7:8],
        cache
    )

    for old, new in zip(
        cache.layers,
        updated.layers
    ):

        torch.testing.assert_close(
            old.key,
            new.key[:, :, :7, :]
        )

        torch.testing.assert_close(
            old.value,
            new.value[:, :, :7, :]
        )


def test_cache_memory(model):

    executor = ModelExecutor(model)

    tokens = torch.randint(
        0, 256, (1, 8),
        device="cuda"
    )

    _, cache = executor.prefill(tokens)

    expected_bytes = (
        2       # K and V
        * 2     # Layers
        * 1     # Batch
        * 2     # KV heads
        * 8     # Tokens
        * 16    # Head dimension
        * 4     # FP32 bytes
    )

    assert cache.memory_bytes == expected_bytes


def test_chunked_input_correctness(model):

    tokens = torch.randint(
        0, 256, (1, 16),
        device="cuda"
    )

    with torch.inference_mode():

        expected = model(tokens)

        _, cache = model(
            tokens[:, :8],
            use_cache=True
        )

        actual, cache = model(

            tokens[:, 8:],

            past_key_values=cache,

            use_cache=True
        )

    torch.testing.assert_close(
        actual,
        expected[:, 8:],
        atol=1e-4,
        rtol=1e-4
    )

    assert cache.seq_len == 16


def test_invalid_decode_shape(model):

    executor = ModelExecutor(model)

    tokens = torch.randint(
        0, 256, (1, 8),
        device="cuda"
    )

    _, cache = executor.prefill(tokens)

    with pytest.raises(ValueError):

        executor.decode(
            tokens[:, :2],
            cache
        )
