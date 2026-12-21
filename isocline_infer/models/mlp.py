import torch
from torch import nn

from isocline_infer.models.swiglu_activation import swiglu_activation


def silu(x):
    return x * torch.sigmoid(x)


class SwiGLU(nn.Module):

    def __init__(
        self,
        hidden_size=896,
        intermediate_size=4864
    ):
        super().__init__()

        self.gate_proj = nn.Linear(
            hidden_size,
            intermediate_size,
            bias=False
        )

        self.up_proj = nn.Linear(
            hidden_size,
            intermediate_size,
            bias=False
        )

        self.down_proj = nn.Linear(
            intermediate_size,
            hidden_size,
            bias=False
        )

    def forward(self, x):

        native = getattr(self, "w4a8_mlp", None)
        if native is not None:
            result = native(x, self)
            if result is not None:
                return result

        packed = getattr(self, "w8a8_gate_up", None)
        if packed is not None:
            combined = packed(x, self.gate_proj, self.up_proj)
            if combined is not None:
                return self.down_proj(combined)

        gate = self.gate_proj(x)

        up = self.up_proj(x)

        combined = swiglu_activation(gate, up)

        return self.down_proj(combined)