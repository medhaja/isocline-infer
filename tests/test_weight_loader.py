
import pytest
import torch

from isocline_infer.models.weight_loader import load_model


@pytest.fixture(scope="module")
def model():

    return load_model(
        "models/qwen-0.5b",
        device="cuda",
        dtype=torch.float16
    )


def test_model_loaded(model):

    for param in model.parameters():

        assert param.device.type == "cuda"

        assert param.dtype == torch.float16

        assert not param.is_meta

        assert not param.requires_grad


def test_parameter_count(model):

    total = sum(
        p.numel()
        for p in model.parameters()
    )

    assert total == 494032768


def test_pretrained_weight_tying(model):

    assert (
        model.lm_head.weight
        is model.model.embed_tokens.weight
    )


def test_pretrained_forward(model):

    input_ids = torch.tensor(
        [[1, 2, 3, 4, 5]],
        device="cuda"
    )

    with torch.inference_mode():

        logits = model(
            input_ids,
            last_token_only=True
        )

    assert logits.shape == (1, 1, 151936)

    assert torch.isfinite(logits).all()
