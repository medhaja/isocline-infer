
import torch
import torch.nn.functional as F

from isocline_infer.models.mlp import SwiGLU, silu


def test_silu():

    x = torch.linspace(
        -10, 10, 1000,
        device="cuda"
    )

    actual = silu(x)
    expected = F.silu(x)

    torch.testing.assert_close(
        actual,
        expected,
        atol=1e-6,
        rtol=1e-6
    )


def test_mlp_shape():

    model = SwiGLU().cuda().half().eval()

    x = torch.randn(
        2, 128, 896,
        device="cuda",
        dtype=torch.float16
    )

    with torch.inference_mode():
        output = model(x)

    assert output.shape == x.shape
    assert torch.isfinite(output).all()


def test_mlp_correctness():

    torch.manual_seed(42)

    model = SwiGLU(
        hidden_size=64,
        intermediate_size=128
    ).cuda().eval()

    x = torch.randn(
        2, 16, 64,
        device="cuda"
    )

    with torch.inference_mode():

        actual = model(x)

        expected = model.down_proj(
            F.silu(model.gate_proj(x))
            * model.up_proj(x)
        )

    torch.testing.assert_close(
        actual,
        expected,
        atol=1e-5,
        rtol=1e-5
    )


def test_mlp_parameter_count():

    model = SwiGLU()

    total_params = sum(
        p.numel() for p in model.parameters()
    )

    expected = 3 * 896 * 4864

    assert total_params == expected
