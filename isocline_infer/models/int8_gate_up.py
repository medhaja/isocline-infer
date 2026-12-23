"""Opt-in INT8 tensor-core gate/up projections for every step, prompts included.

Weights are quantized once at startup, with input scales calibrated on a small
fixed text set. Activations are quantized per token, so a token's result does
not depend on which other requests share its batch. down_proj, attention and
the head keep FP16. Install before any CUDA Graph is captured.
"""
import os

import torch

from isocline_infer.models.mlp import SwiGLU

FLAG = "ISOCLINE_INFER_INT8_GATE_UP"
TILE = (64, 64, 64, 4, 3)


def enabled():
    value = os.environ.get(FLAG, "0")
    if value not in ("0", "1"):
        raise ValueError(f"{FLAG} must be 0 or 1")
    return value == "1"


class Int8GateUp:
    """Holds the INT8 weights outside the module tree and replaces forward."""

    def __init__(self, mlp, scale):
        from isocline_infer.kernels.w8a8_fused_swiglu import fused_gate_up
        from isocline_infer.kernels.w8a8_triton import quantize_weights
        self.mlp, self.kernel = mlp, fused_gate_up
        weights = torch.cat((mlp.gate_proj.weight, mlp.up_proj.weight), dim=0)
        self.weights, self.scales = quantize_weights(weights, input_scale=scale)
        self.inverse_scale = scale.reciprocal().contiguous()

    @property
    def bytes(self):
        return sum(t.numel() * t.element_size() for t in (self.weights, self.scales, self.inverse_scale))

    def forward(self, x):
        return self.mlp.down_proj(self.kernel(
            x.contiguous(), self.weights, self.scales, inverse_scale=self.inverse_scale, tile=TILE))


def install(model, model_path):
    from isocline_infer.models.w8a8_smoothing import calibrate
    layers = [layer.mlp for layer in model.model.layers]
    for mlp in layers:
        if (type(mlp) is not SwiGLU or "forward" in vars(mlp)
                or any(type(m) is not torch.nn.Linear or m.weight.dtype != torch.float16
                       for m in (mlp.gate_proj, mlp.up_proj, mlp.down_proj))):
            raise ValueError("INT8 gate/up needs unquantized FP16 MLPs")
    scales, _ = calibrate(model, model_path, "smooth_mlp")
    with torch.no_grad():
        prepared = [Int8GateUp(mlp, scales[f"{i}.gate_up"]) for i, mlp in enumerate(layers)]
    for mlp, cache in zip(layers, prepared):
        mlp.forward = cache.forward
    with torch.inference_mode():
        # Compile now, not on the first request.
        layers[0](torch.zeros((1, 1, layers[0].gate_proj.in_features), dtype=torch.float16,
                              device=layers[0].gate_proj.weight.device))
    print(f"[Isocline Infer] INT8 gate/up: {len(prepared)} layers, "
          f"{sum(p.bytes for p in prepared) / 2**20:.0f} MiB", flush=True)
    return prepared


def remove(model):
    """Undo install(); graphs captured with INT8 must be discarded first."""
    for layer in model.model.layers:
        vars(layer.mlp).pop("forward", None)
