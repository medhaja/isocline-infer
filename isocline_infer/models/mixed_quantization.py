"""Explicit projection-type W4A16/W8A16/FP16 reference conversion."""
from dataclasses import dataclass

import torch
from torch import nn
from isocline_infer.models.int4_quantization import Int4Linear, validate_group_size
from isocline_infer.models.quantization import Int8Linear

PROJECTIONS = (
    "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
    "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
)
MODES = ("int4", "int8", "fp16")


@dataclass(frozen=True)
class MixedReport:
    counts: dict
    original_bytes: int
    stored_bytes: int


@torch.no_grad()
def quantize_mixed_model(model, policy, group_size=64):
    """Mutate a freshly loaded FP16 model; policy must name all seven paths.

    Both integer modes use reference dequantization, not native kernels.
    Embeddings, head, norms, bias dtype, and cache are not quantized.
    Do not reuse a partly converted model after an exception.
    """
    validate_group_size(group_size)
    if set(policy) != set(PROJECTIONS) or any(v not in MODES for v in policy.values()):
        raise ValueError("Policy must specify all seven projections with valid precision")
    layers = model.model.layers
    if not len(layers):
        raise ValueError("No decoder layers")
    for layer in layers:
        for path in PROJECTIONS:
            m = layer.get_submodule(path)
            if not isinstance(m, nn.Linear) or m.weight.is_meta or m.weight.dtype != torch.float16:
                raise TypeError(f"Expected materialized FP16 nn.Linear: {path}")
            if not torch.isfinite(m.weight).all().item():
                raise ValueError(f"Nonfinite weight: {path}")
    counts = dict.fromkeys(MODES, 0)
    before = after = 0
    for layer in layers:
        for path in PROJECTIONS:
            parent_path, leaf = path.rsplit(".", 1)
            parent = layer.get_submodule(parent_path)
            old = getattr(parent, leaf)
            mode = policy[path]
            counts[mode] += 1
            old_bytes = old.weight.numel() * old.weight.element_size()
            before += old_bytes
            if mode == "int4":
                new = Int4Linear.from_linear(old, group_size)
                after += new.packed_weight.numel() + new.scales.numel() * 4
            elif mode == "int8":
                new = Int8Linear.from_linear(old)
                after += new.qweight.numel() + new.scales.numel() * 4
            else:
                new = old
                after += old_bytes
            setattr(parent, leaf, new)
            del old, new
    return MixedReport(counts, before, after)
