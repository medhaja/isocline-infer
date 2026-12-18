
import torch

from isocline_infer.config import ModelConfig
from isocline_infer.models.decoder import DecoderLayer


def test_decoder_shape():

    config = ModelConfig()

    layer = DecoderLayer(
        config
    ).cuda().half().eval()

    x = torch.randn(
        2, 128, config.hidden_size,
        device="cuda",
        dtype=torch.float16
    )

    with torch.inference_mode():
        output = layer(x)

    assert output.shape == x.shape

    assert torch.isfinite(output).all()


def test_decoder_parameter_count():

    config = ModelConfig()

    layer = DecoderLayer(config)

    parameters = sum(
        p.numel()
        for p in layer.parameters()
    )

    assert parameters == 14912384


def test_residual_connections():

    config = ModelConfig(
        hidden_size=64,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2
    )

    layer = DecoderLayer(
        config
    ).cuda().eval()

    # Disable attention and MLP branches.
    with torch.no_grad():

        for p in layer.self_attn.parameters():
            p.zero_()

        for p in layer.mlp.parameters():
            p.zero_()

    x = torch.randn(
        1, 8, 64,
        device="cuda"
    )

    with torch.inference_mode():
        output = layer(x)

    # Only residual paths remain.
    torch.testing.assert_close(output, x)
