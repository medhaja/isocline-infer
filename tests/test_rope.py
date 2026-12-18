
import torch

from isocline_infer.models.rope import (
    RotaryEmbedding,
    apply_rotary_embedding
)


def test_rope_shape():

    q = torch.randn(2, 14, 128, 64, device="cuda")
    k = torch.randn(2, 2, 128, 64, device="cuda")

    positions = torch.arange(
        128, device="cuda"
    ).expand(2, -1)

    rope = RotaryEmbedding(64)

    cos, sin = rope(q, positions)

    q_rot, k_rot = apply_rotary_embedding(
        q, k, cos, sin
    )

    assert q_rot.shape == q.shape
    assert k_rot.shape == k.shape


def test_rope_position_zero():

    q = torch.randn(1, 14, 1, 64, device="cuda")
    k = torch.randn(1, 2, 1, 64, device="cuda")

    positions = torch.zeros(
        1, 1, device="cuda", dtype=torch.long
    )

    rope = RotaryEmbedding(64)

    cos, sin = rope(q, positions)

    q_rot, k_rot = apply_rotary_embedding(
        q, k, cos, sin
    )

    torch.testing.assert_close(q, q_rot)
    torch.testing.assert_close(k, k_rot)


def test_rope_preserves_norm():

    q = torch.randn(1, 14, 128, 64, device="cuda")

    positions = torch.arange(
        128, device="cuda"
    ).unsqueeze(0)

    rope = RotaryEmbedding(64)

    cos, sin = rope(q, positions)

    q_rot, _ = apply_rotary_embedding(
        q, q, cos, sin
    )

    torch.testing.assert_close(
        q.norm(dim=-1),
        q_rot.norm(dim=-1),
        atol=1e-5,
        rtol=1e-5
    )
