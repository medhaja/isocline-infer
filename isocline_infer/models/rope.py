
import torch
from torch import nn


def rotate_half(x):
    """
    Qwen/Llama-style half-split rotation.
    """
    x1, x2 = x.chunk(2, dim=-1)

    return torch.cat((-x2, x1), dim=-1)


class RotaryEmbedding(nn.Module):

    def __init__(self, head_dim, base=1000000.0):
        super().__init__()

        assert head_dim % 2 == 0

        self.head_dim = head_dim
        self.base = base

    def forward(self, x, position_ids):
        """
        x: [batch, heads, seq_len, head_dim]
        position_ids: [batch, seq_len]
        """

        indices = torch.arange(
            0,
            self.head_dim,
            2,
            device=x.device,
            dtype=torch.float32
        )

        inv_freq = 1.0 / (
            self.base ** (indices / self.head_dim)
        )

        freqs = (
            position_ids.float().unsqueeze(-1)
            * inv_freq
        )

        embeddings = torch.cat(
            (freqs, freqs), dim=-1
        )

        cos = embeddings.cos().to(x.dtype)
        sin = embeddings.sin().to(x.dtype)

        return cos.unsqueeze(1), sin.unsqueeze(1)


def apply_rotary_embedding(q, k, cos, sin):

    q_rotated = (
        q * cos + rotate_half(q) * sin
    )

    k_rotated = (
        k * cos + rotate_half(k) * sin
    )

    return q_rotated, k_rotated
