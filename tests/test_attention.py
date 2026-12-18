
import pytest
import torch
import torch.nn.functional as F

from isocline_infer.models.attention import (
    Attention,
    repeat_kv,
    scaled_dot_product_attention
)


@pytest.mark.parametrize("kv_heads", [14, 2, 1])
def test_attention_shape(kv_heads):

    model = Attention(
        num_heads=14,
        num_kv_heads=kv_heads
    ).cuda().half().eval()

    x = torch.randn(
        2, 128, 896,
        device="cuda",
        dtype=torch.float16
    )

    with torch.inference_mode():
        output = model(x)

    assert output.shape == x.shape
    assert torch.isfinite(output).all()


def test_repeat_kv():

    x = torch.tensor(
        [[[[1.0]], [[2.0]]]]
    )

    output = repeat_kv(x, 3)

    expected = torch.tensor(
        [1., 1., 1., 2., 2., 2.]
    )

    torch.testing.assert_close(
        output.flatten(), expected
    )


def test_attention_against_pytorch():

    q = torch.randn(
        2, 14, 128, 64, device="cuda"
    )

    k = torch.randn(
        2, 14, 128, 64, device="cuda"
    )

    v = torch.randn(
        2, 14, 128, 64, device="cuda"
    )

    actual = scaled_dot_product_attention(
        q, k, v, causal=True
    )

    expected = F.scaled_dot_product_attention(
        q, k, v,
        is_causal=True,
        dropout_p=0.0
    )

    torch.testing.assert_close(
        actual,
        expected,
        atol=1e-4,
        rtol=1e-4
    )


def test_causal_mask():

    q = torch.zeros(
        1, 1, 3, 4, device="cuda"
    )

    k = torch.zeros_like(q)

    v = torch.tensor(
        [[[
            [1., 1., 1., 1.],
            [2., 2., 2., 2.],
            [3., 3., 3., 3.]
        ]]],
        device="cuda"
    )

    output = scaled_dot_product_attention(
        q, k, v, causal=True
    )

    expected = torch.tensor(
        [[[
            [1., 1., 1., 1.],
            [1.5, 1.5, 1.5, 1.5],
            [2., 2., 2., 2.]
        ]]],
        device="cuda"
    )

    torch.testing.assert_close(
        output, expected
    )
