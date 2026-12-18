
import torch

from isocline_infer.config import ModelConfig
from isocline_infer.models.qwen import QwenForCausalLM


def tiny_config():

    return ModelConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=512,
        tie_word_embeddings=True
    )


def test_model_shape():

    config = tiny_config()

    model = QwenForCausalLM(
        config
    ).cuda().eval()

    input_ids = torch.randint(
        0, config.vocab_size,
        (2, 16),
        device="cuda"
    )

    with torch.inference_mode():
        logits = model(input_ids)

    assert logits.shape == (2, 16, 256)
    assert torch.isfinite(logits).all()


def test_weight_tying():

    model = QwenForCausalLM(
        tiny_config()
    )

    assert (
        model.lm_head.weight
        is model.model.embed_tokens.weight
    )

    assert (
        model.lm_head.weight.data_ptr()
        ==
        model.model.embed_tokens.weight.data_ptr()
    )


def test_last_token_logits():

    config = tiny_config()

    model = QwenForCausalLM(
        config
    ).cuda().eval()

    input_ids = torch.randint(
        0, config.vocab_size,
        (2, 16),
        device="cuda"
    )

    with torch.inference_mode():

        full = model(input_ids)

        last = model(
            input_ids,
            last_token_only=True
        )

    assert last.shape == (2, 1, 256)

    torch.testing.assert_close(
        full[:, -1:, :],
        last,
        atol=1e-4,
        rtol=1e-4
    )


def test_causal_behavior():

    torch.manual_seed(42)

    config = tiny_config()

    model = QwenForCausalLM(
        config
    ).cuda().eval()

    original = torch.tensor(
        [[1, 2, 3, 4]],
        device="cuda"
    )

    modified = torch.tensor(
        [[1, 2, 3, 99]],
        device="cuda"
    )

    with torch.inference_mode():

        logits_a = model(original)

        logits_b = model(modified)

    # Changing a future token must not
    # affect logits at earlier positions.

    torch.testing.assert_close(
        logits_a[:, :3, :],
        logits_b[:, :3, :],
        atol=1e-4,
        rtol=1e-4
    )


def test_untied_weights():

    config = tiny_config()
    config.tie_word_embeddings = False

    model = QwenForCausalLM(config)

    assert (
        model.lm_head.weight.data_ptr()
        !=
        model.model.embed_tokens.weight.data_ptr()
    )
