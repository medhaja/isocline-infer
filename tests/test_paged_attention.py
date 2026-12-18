
import pytest
import torch

from isocline_infer.models.attention import (
    repeat_kv,
    scaled_dot_product_attention
)

from isocline_infer.models.paged_attention import (
    grouped_attention
)


@pytest.mark.parametrize(
    "kv_heads",
    [1, 2, 4]
)
@pytest.mark.parametrize(
    "q_len,k_len",
    [(8, 8), (1, 16), (3, 16)]
)
def test_grouped_attention(
    kv_heads,
    q_len,
    k_len
):

    q = torch.randn(
        1, 4, q_len, 16,
        device="cuda"
    )

    k = torch.randn(
        1, kv_heads, k_len, 16,
        device="cuda"
    )

    v = torch.randn_like(k)

    groups = 4 // kv_heads

    expected = scaled_dot_product_attention(

        q,

        repeat_kv(k, groups),

        repeat_kv(v, groups),

        causal=True
    )

    actual = grouped_attention(
        q,
        k,
        v
    )

    torch.testing.assert_close(
        actual,
        expected,
        atol=1e-4,
        rtol=1e-4
    )
