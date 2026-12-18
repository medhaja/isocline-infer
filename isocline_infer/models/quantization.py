"""Correctness-first W8A16 reference backend (inference only).

Weights: signed int8, symmetric per output channel. Scales: float32.
The reference forward materializes a floating-point weight; it is not a
fused quantized GEMM. Convert only after loading/moving the FP model.
"""

from dataclasses import dataclass
import os

import torch
from torch import nn
from torch.nn import functional as F


_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_PROJECTIONS = (
    "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
    "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
)


def _check_weight(weight):
    if weight.ndim != 2 or min(weight.shape) == 0:
        raise ValueError("Expected a nonempty [out_features, in_features] weight")
    if weight.is_meta or weight.dtype not in _SUPPORTED_DTYPES:
        raise ValueError("Expected a materialized FP16, BF16 or FP32 weight")


@torch.no_grad()
def quantize_per_channel_int8(weight):
    """Return contiguous int8 weights and FP32 scales, one scale per row.

    All-zero rows receive scale 1. Finite validation is a startup-only
    operation (may synchronize CUDA), never called from forward/capture.
    """
    _check_weight(weight)
    w = weight.detach().float()
    if not torch.isfinite(w).all().item():
        raise ValueError("Cannot quantize non-finite weights")
    max_abs = w.abs().amax(dim=1)
    scales = torch.where(
        max_abs == 0,
        torch.ones_like(max_abs),
        (max_abs / 127.0).clamp_min(torch.finfo(torch.float32).tiny),
    )
    qweight = (w / scales[:, None]).round().clamp(-127, 127).to(torch.int8)
    return qweight.contiguous(), scales.contiguous()


class Int8Linear(nn.Module):
    """Drop-in inference forward for nn.Linear, with compressed buffers.

    This module deliberately does not expose a floating-point .weight
    parameter. Original checkpoint loading must precede replacement.
    """

    def __init__(self, qweight, scales, bias=None, *, backend="reference"):
        super().__init__()
        # ISOCLINE_INFER_ADAPTIVE_INT8_V1
        if backend not in ("reference", "adaptive"):
            raise ValueError("Unsupported INT8 backend")
        self.int8_backend = "reference"
        self._native_device = None
        if backend == "adaptive" and qweight.is_cuda:
            from isocline_infer.kernels.int8_dispatch import prepare_adaptive
            if prepare_adaptive(qweight.device.index):
                self.int8_backend = "adaptive"
                self._native_device = qweight.device
        if qweight.ndim != 2 or min(qweight.shape) == 0 or qweight.dtype != torch.int8:
            raise ValueError("qweight must be a nonempty 2D int8 tensor")
        self.out_features, self.in_features = qweight.shape
        if scales.shape != (self.out_features,) or scales.dtype != torch.float32:
            raise ValueError("Expected one FP32 scale per output channel")
        if scales.device != qweight.device or qweight.is_meta:
            raise ValueError("Expected materialized weights/scales on the same device")
        if bias is not None and (
            bias.shape != (self.out_features,) or bias.device != qweight.device
            or bias.dtype not in _SUPPORTED_DTYPES
        ):
            raise ValueError("Invalid bias shape, device or dtype")
        self.register_buffer("qweight", qweight.detach().contiguous())
        self.register_buffer("scales", scales.detach().contiguous())
        self.register_buffer("bias", None if bias is None else bias.detach().contiguous())
        self.eval()

    @classmethod
    @torch.no_grad()
    def from_linear(cls, linear, *, backend="reference"):
        if not isinstance(linear, nn.Linear):
            raise TypeError("Expected nn.Linear")
        qweight, scales = quantize_per_channel_int8(linear.weight)
        return cls(qweight, scales, linear.bias, backend=backend)

    def dequantize(self, dtype=torch.float16):
        if dtype not in _SUPPORTED_DTYPES:
            raise ValueError("Unsupported dequantization dtype")
        if self.scales.dtype != torch.float32:
            raise RuntimeError("INT8 scales must stay FP32; convert model dtype before quantization")
        # FP32 multiplication avoids early rounding of small scales.
        return (self.qweight * self.scales[:, None]).to(dtype=dtype)

    def forward(self, x):
        if x.dtype not in _SUPPORTED_DTYPES or x.device != self.qweight.device:
            raise ValueError("Unsupported activation dtype or device")
        if x.ndim == 0 or x.shape[-1] != self.in_features:
            raise ValueError("Incorrect activation input feature dimension")
        if self.int8_backend == "adaptive" and x.device == self._native_device:
            from isocline_infer.kernels.int8_dispatch import dispatch_native
            result = dispatch_native(x, self.qweight, self.scales, self.bias)
            if result is not None:
                return result
        weight = self.dequantize(x.dtype)
        bias = None if self.bias is None else self.bias.to(dtype=x.dtype)
        return F.linear(x, weight, bias)

    def extra_repr(self):
        return (f"in_features={self.in_features}, out_features={self.out_features}, "
                f"bias={self.bias is not None}, format=int8_per_channel_reference")


@dataclass(frozen=True)
class QuantizationReport:
    layers: int
    weight_elements: int
    original_bytes: int
    quantized_bytes: int

    @property
    def saved_bytes(self):
        return self.original_bytes - self.quantized_bytes


@torch.no_grad()
def quantize_model_int8(model):
    """Replace only Qwen transformer projections, before graph capture.

    Preserves the embedding, tied LM head, norms, and cache dtype. The
    model is mutated in-place; discard it if conversion raises midway.
    Returns weight-storage statistics excluding unchanged biases.
    """
    layers = model.model.layers
    if len(layers) == 0:
        raise ValueError("No transformer layers to quantize")

    # Validate the layout without retaining references to every FP weight.
    for layer in layers:
        for path in _PROJECTIONS:
            linear = layer.get_submodule(path)
            if not isinstance(linear, nn.Linear):
                raise TypeError(f"Expected unquantized nn.Linear at {path}")
            _check_weight(linear.weight)
    backend = os.environ.get("ISOCLINE_INFER_INT8_BACKEND", "reference")
    if backend not in ("reference", "adaptive"):
        raise ValueError(f"Unsupported INT8 backend: {backend!r}")
    count = elements = before = after = 0
    for layer in layers:
        for path in _PROJECTIONS:
            parent_path, name = path.rsplit(".", 1)
            parent = layer.get_submodule(parent_path)
            linear = getattr(parent, name)
            elements += linear.weight.numel()
            before += linear.weight.numel() * linear.weight.element_size()
            replacement = Int8Linear.from_linear(linear, backend=backend)
            after += replacement.qweight.numel() * replacement.qweight.element_size()
            after += replacement.scales.numel() * replacement.scales.element_size()
            setattr(parent, name, replacement)
            count += 1
            del linear
    active = sum(isinstance(m, Int8Linear) and m.int8_backend == "adaptive"
                 for m in model.modules())
    print(f"[Isocline Infer] INT8 backend requested: {backend}; adaptive modules: {active}/{count}", flush=True)
    return QuantizationReport(count, elements, before, after)
