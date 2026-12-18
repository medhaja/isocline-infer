
import os

import torch
from torch import nn


NATIVE_RMSNORM_ENABLED = (
    os.environ.get(
        "ISOCLINE_INFER_NATIVE_RMSNORM", "0"
    ) == "1"
)

_NATIVE_KERNEL = None


def initialize_native_rmsnorm():
    global _NATIVE_KERNEL

    if _NATIVE_KERNEL is None:
        from isocline_infer.kernels.rmsnorm import load_extension

        _NATIVE_KERNEL = load_extension()

        print(
            "[Isocline Infer] Native CUDA RMSNorm enabled",
            flush=True,
        )

    return _NATIVE_KERNEL


class RMSNorm(nn.Module):

    def __init__(
        self,
        hidden_size,
        eps=1e-6,
    ):
        super().__init__()

        self.weight = nn.Parameter(
            torch.ones(hidden_size)
        )

        self.eps = eps

    def forward_torch(self, x):
        input_dtype = x.dtype

        x = x.float()

        variance = x.square().mean(
            dim=-1,
            keepdim=True,
        )

        x = x * torch.rsqrt(
            variance + self.eps
        )

        return self.weight * x.to(input_dtype)

    def forward_native(self, x):
        kernel = _NATIVE_KERNEL

        if kernel is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "Initialize native RMSNorm "
                    "before CUDA Graph capture"
                )

            kernel = initialize_native_rmsnorm()

        return kernel.forward(
            x,
            self.weight,
            self.eps,
        )

    def forward(self, x):

        if (
            NATIVE_RMSNORM_ENABLED
            and x.is_cuda
            and self.weight.is_cuda
            and x.device == self.weight.device
            and x.dtype == torch.float16
            and self.weight.dtype == torch.float16
            and x.is_contiguous()
            and self.weight.is_contiguous()
            and not torch.is_grad_enabled()
        ):
            return self.forward_native(x)

        return self.forward_torch(x)
