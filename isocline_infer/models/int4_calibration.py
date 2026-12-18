"""Groupwise activation-weighted scale search for the existing signed INT4 format.

This is a diagonal second-moment reconstruction proxy, not the full AWQ or
GPTQ algorithm. It changes only codes and scales, not inference layout.
"""
import torch
from torch import nn
from torch.nn import functional as F

from isocline_infer.models.int4_quantization import Int4Linear, validate_group_size
from isocline_infer.models.mixed_quantization import PROJECTIONS

RATIOS = (1.0, .95, .90, .85, .80, .75, .70, .65, .60)


@torch.no_grad()
def quantize_calibrated_int4(weight, importance=None, group_size=64):
    """Search per row/group scales; include the original max-abs candidate.

    importance is the nonnegative input-channel mean square. If absent,
    all real channels have equal importance. Optimize reconstruction after
    rounding dequantized weights to the original weight dtype.
    """
    validate_group_size(group_size)
    if (weight.ndim != 2 or min(weight.shape) == 0 or weight.is_meta
            or weight.dtype not in (torch.float16, torch.bfloat16, torch.float32)):
        raise ValueError("Expected materialized floating [N,K] weight")
    if not torch.isfinite(weight).all().item():
        raise ValueError("Nonfinite weight")
    n, k = weight.shape
    g = (k + group_size - 1) // group_size
    pad = g * group_size - k
    if importance is None:
        imp = torch.ones(k, device=weight.device, dtype=torch.float32)
    else:
        if importance.shape != (k,) or importance.device != weight.device or not importance.is_floating_point():
            raise ValueError("Importance must be floating [K] on weight device")
        imp = importance.float()
        if not torch.isfinite(imp).all().item() or (imp < 0).any().item():
            raise ValueError("Importance must be finite and nonnegative")
        maximum = imp.max()
        # Keep unobserved channels numerically protected; all-zero fallback.
        imp = torch.where(maximum > 0, (imp / maximum.clamp_min(torch.finfo(torch.float32).tiny)).clamp_min(1e-4),
                          torch.ones_like(imp))
    w = F.pad(weight.detach().float(), (0, pad)).reshape(n, g, group_size)
    imp = F.pad(imp, (0, pad)).reshape(1, g, group_size)
    max_abs = w.abs().amax(dim=-1)
    tiny = torch.finfo(torch.float32).tiny
    base = torch.where(max_abs == 0, torch.ones_like(max_abs), (max_abs / 7).clamp_min(tiny))

    def score(scale):
        q = (w / scale.unsqueeze(-1)).round().clamp(-7, 7)
        # The reference inference dequantizes into activation dtype.
        deq = (q * scale.unsqueeze(-1)).to(weight.dtype).float()
        error = ((w - deq).square() * imp).sum(dim=-1)
        return q, error

    best = base
    best_q, best_err = score(base)
    for ratio in RATIOS:
        scale = torch.where(max_abs == 0, base, (base * ratio).clamp_min(tiny))
        q, err = score(scale)
        better = err < best_err
        best = torch.where(better, scale, best)
        best_q = torch.where(better.unsqueeze(-1), q, best_q)
        best_err = torch.where(better, err, best_err)
        # One weighted least-squares scale update for the current integer codes.
        denom = (q.square() * imp).sum(dim=-1)
        numer = (q * w * imp).sum(dim=-1)
        refined = torch.where(denom > 0, (numer / denom.clamp_min(tiny)).clamp_min(tiny), scale)
        q2, err2 = score(refined)
        better = err2 < best_err
        best = torch.where(better, refined, best)
        best_q = torch.where(better.unsqueeze(-1), q2, best_q)
        best_err = torch.where(better, err2, best_err)

    q = best_q.reshape(n, g * group_size).to(torch.int8)
    low = (q[:, 0::2].to(torch.int16) & 15).to(torch.uint8)
    high = (q[:, 1::2].to(torch.int16) & 15).to(torch.uint8)
    return (low | (high << 4)).contiguous(), best.contiguous()


def projections(model):
    for idx, layer in enumerate(model.model.layers):
        for path in PROJECTIONS:
            module = layer.get_submodule(path)
            if not isinstance(module, nn.Linear) or module.weight.is_meta:
                raise TypeError(f"Expected original materialized nn.Linear: {idx}.{path}")
            yield (idx, path), layer, module


@torch.no_grad()
def collect_input_moments(model, inputs):
    """Accumulate FP32 per-channel mean squares using pre-hooks on FP layers.

    inputs must be nonempty token tensors appropriate for model(x).
    Fail if any target projection was bypassed.
    """
    stats = {}
    handles = []
    def hook_for(key):
        def prehook(module, args):
            x = args[0].detach().reshape(-1, module.in_features).float()
            s = x.square().sum(dim=0)
            if key in stats:
                old, count = stats[key]
                old.add_(s)
                stats[key] = (old, count + x.shape[0])
            else:
                stats[key] = (s, x.shape[0])
        return prehook
    expected = set()
    try:
        for key, _, module in projections(model):
            expected.add(key)
            handles.append(module.register_forward_pre_hook(hook_for(key)))
        for x in inputs:
            model(x)
    finally:
        for h in handles:
            h.remove()
    if set(stats) != expected or not expected:
        raise RuntimeError("Calibration did not reach every projection")
    result = {}
    for key, (s, count) in stats.items():
        if not count or not torch.isfinite(s).all().item():
            raise RuntimeError(f"Invalid activation calibration at {key}")
        result[key] = s / count
    return result


@torch.no_grad()
def convert_calibrated_model(model, moments=None, group_size=64):
    """Replace the seven projections per decoder layer with Int4Linear.

    moments=None performs uniform MSE scale search. Otherwise use recorded
    input mean squares. Calibration data are not stored in the model.
    """
    validate_group_size(group_size)
    expected = {key for key, _, _ in projections(model)}
    if not expected:
        raise ValueError("No decoder projections")
    if moments is not None and set(moments) != expected:
        raise ValueError("Calibration moments must match all target projections")
    count = 0
    for key, layer, old in projections(model):
        packed, scales = quantize_calibrated_int4(old.weight,
            None if moments is None else moments[key], group_size)
        parent, name = key[1].rsplit(".", 1)
        replacement = Int4Linear(packed, scales, old.in_features, group_size, old.bias)
        setattr(layer.get_submodule(parent), name, replacement)
        count += 1
        del old, replacement
    return count
