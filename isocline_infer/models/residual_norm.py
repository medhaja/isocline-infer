
import os

import torch


FUSED_RESIDUAL_RMSNORM_ENABLED = (
    os.environ.get(
        "ISOCLINE_INFER_FUSED_RESIDUAL_RMSNORM", "0"
    ) == "1"
)

_FUSED_KERNEL = None


def initialize_fused_residual_rmsnorm():
    global _FUSED_KERNEL

    if _FUSED_KERNEL is None:
        from isocline_infer.kernels.fused_residual_rmsnorm import (
            load_extension,
        )

        _FUSED_KERNEL = load_extension()

        print(
            "[Isocline Infer] Fused residual RMSNorm enabled",
            flush=True,
        )

    return _FUSED_KERNEL


def residual_rmsnorm(x, residual, norm):

    weight = norm.weight

    eligible = (
        FUSED_RESIDUAL_RMSNORM_ENABLED
        and not torch.is_grad_enabled()
        and x.is_cuda
        and residual.is_cuda
        and weight.is_cuda
        and x.device == residual.device
        and x.device == weight.device
        and x.dtype == torch.float16
        and residual.dtype == torch.float16
        and weight.dtype == torch.float16
        and x.shape == residual.shape
        and x.ndim >= 1
        and weight.ndim == 1
        and x.shape[-1] == weight.numel()
        and x.is_contiguous()
        and residual.is_contiguous()
        and weight.is_contiguous()
    )

    if eligible:
        kernel = _FUSED_KERNEL

        if kernel is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "Initialize fused residual RMSNorm "
                    "before CUDA Graph capture"
                )

            kernel = initialize_fused_residual_rmsnorm()

        summed, normalized = kernel.forward(
            residual,
            x,
            weight,
            norm.eps,
        )

        return summed, normalized

    summed = residual + x

    return summed, norm(summed)
