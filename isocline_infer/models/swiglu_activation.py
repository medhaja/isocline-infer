
import os
import torch
import torch.nn.functional as F


FUSED_SWIGLU_ENABLED = (
    os.environ.get(
        "ISOCLINE_INFER_FUSED_SWIGLU", "0"
    ) == "1"
)

_FUSED_KERNEL = None


def initialize_fused_swiglu():
    global _FUSED_KERNEL

    if _FUSED_KERNEL is None:
        from isocline_infer.kernels.fused_swiglu import (
            load_extension,
        )

        _FUSED_KERNEL = load_extension()

        print(
            "[Isocline Infer] Fused SwiGLU enabled",
            flush=True,
        )

    return _FUSED_KERNEL


def swiglu_activation(gate, up):

    eligible = (
        FUSED_SWIGLU_ENABLED
        and not torch.is_grad_enabled()
        and gate.is_cuda
        and up.is_cuda
        and gate.device == up.device
        and gate.dtype == torch.float16
        and up.dtype == torch.float16
        and gate.shape == up.shape
        and gate.is_contiguous()
        and up.is_contiguous()
    )

    if eligible:

        kernel = _FUSED_KERNEL

        if kernel is None:

            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "Initialize fused SwiGLU "
                    "before CUDA Graph capture"
                )

            kernel = initialize_fused_swiglu()

        return kernel.forward(gate, up)

    return (gate * torch.sigmoid(gate)) * up
