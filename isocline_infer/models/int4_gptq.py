"""Experimental block-diagonal GPTQ-style W4A16 quantization.

Compute per-input-group X^T X, damp, then use the Cholesky factor of the
inverse Hessian to compensate quantization errors in later columns of the
same group. No cross-group compensation or sequential layer recalibration.
The persistent signed INT4 layout is exactly the existing Isocline Infer layout.
"""
import math

import torch
from torch.nn import functional as F

from isocline_infer.models.int4_calibration import projections, quantize_calibrated_int4
from isocline_infer.models.int4_quantization import (
    Int4Linear, quantize_groupwise_int4, unpack_int4, validate_group_size,
)


@torch.no_grad()
def group_gram(x, group_size=64):
    """Sum of outer products, one FP32 Gram matrix per K group."""
    validate_group_size(group_size)
    if x.ndim < 2 or x.shape[-1] <= 0 or x.numel() == 0 or not x.is_floating_point():
        raise ValueError("Expected nonempty floating activations [..., K]")
    k = x.shape[-1]
    groups = (k + group_size - 1) // group_size
    rows = x.detach().reshape(-1, k).float()
    rows = F.pad(rows, (0, groups * group_size - k))
    rows = rows.reshape(-1, groups, group_size).transpose(0, 1).contiguous()
    return torch.bmm(rows.transpose(1, 2), rows), rows.shape[1]


@torch.no_grad()
def collect_group_hessians(model, inputs, group_size=64, row_chunk=128):
    """Collect FP32 groupwise second moments on original floating projections.

    Each input is an unpadded token tensor suitable for model(x). Hooks only
    run during calibration; all returned statistics reside on CPU.
    """
    validate_group_size(group_size)
    if type(row_chunk) is not int or row_chunk <= 0:
        raise ValueError("row_chunk must be positive")
    stats = {}
    handles = []
    expected = set()

    def hook_for(key):
        def hook(module, args):
            x = args[0].detach().reshape(-1, module.in_features)
            for chunk in x.split(row_chunk, dim=0):
                gram, count = group_gram(chunk, group_size)
                if key in stats:
                    previous, n = stats[key]
                    previous.add_(gram)
                    stats[key] = (previous, n + count)
                else:
                    stats[key] = (gram, count)
        return hook

    try:
        for key, _, module in projections(model):
            expected.add(key)
            handles.append(module.register_forward_pre_hook(hook_for(key)))
        for tokens in inputs:
            model(tokens)
    finally:
        for handle in handles:
            handle.remove()
    if not expected or set(stats) != expected:
        raise RuntimeError("Calibration did not reach every projection")
    result = {}
    for key, (gram, count) in stats.items():
        if count <= 0 or not torch.isfinite(gram).all().item():
            raise RuntimeError(f"Invalid calibration statistics: {key}")
        result[key] = (gram / count).cpu()
    return result


def _prepare_hessian(hessian, groups, group_size, device, damping):
    if not isinstance(hessian, torch.Tensor) or not hessian.is_floating_point():
        raise ValueError("Expected floating group Hessians")
    if hessian.shape != (groups, group_size, group_size):
        raise ValueError("Hessian shape does not match input groups")
    if not math.isfinite(damping) or damping <= 0:
        raise ValueError("damping must be positive and finite")
    h = hessian.detach().to(device=device, dtype=torch.float32)
    if not torch.isfinite(h).all().item():
        raise ValueError("Nonfinite Hessian")
    if (h.diagonal(dim1=-2, dim2=-1) < 0).any().item():
        raise ValueError("Negative Hessian diagonal")
    if not torch.allclose(h, h.transpose(-1, -2), rtol=1e-4, atol=1e-6):
        raise ValueError("Hessian must be symmetric")
    h = (h + h.transpose(-1, -2)) * 0.5
    # Stabilize different activation scales. Groupwise positive rescaling
    # does not alter the ordering of candidates within each group.
    maximum = h.diagonal(dim1=-2, dim2=-1).amax(dim=-1)
    h = h / torch.where(maximum > 0, maximum, torch.ones_like(maximum))[:, None, None]
    hd = h.clone()
    diag = hd.diagonal(dim1=-2, dim2=-1)
    diag.add_((diag.mean(dim=-1) * damping).clamp_min(1e-6)[:, None])
    chol, info = torch.linalg.cholesky_ex(hd)
    if info.any().item():
        raise ValueError("Damped Hessian is not positive definite")
    inverse = torch.cholesky_inverse(chol)
    # Numerical symmetry before the second decomposition.
    inverse = (inverse + inverse.transpose(-1, -2)) * 0.5
    upper, info = torch.linalg.cholesky_ex(inverse, upper=True)
    if info.any().item() or not torch.isfinite(upper).all().item():
        raise ValueError("Inverse Hessian factorization failed")
    return h.contiguous(), upper.contiguous()


@torch.no_grad()
def quantize_gptq_int4(weight, hessian, group_size=64, damping=0.01, row_chunk=1024):
    """Return packed codes, FP32 scales and local reconstruction diagnostics.

    Start with the better of max-abs and diagonal-weighted quantization,
    under the measured block quadratic objective. Try GPTQ-style greedy
    compensation at the chosen scale. Retain that starting candidate if the
    compensated codes do not improve this objective. Storage and inference
    cost are unchanged. The calibration objective is not a quality guarantee.
    """
    validate_group_size(group_size)
    if (weight.ndim != 2 or min(weight.shape) == 0 or weight.is_meta
            or weight.dtype not in (torch.float16, torch.bfloat16, torch.float32)):
        raise ValueError("Expected materialized floating [N,K] weight")
    if not torch.isfinite(weight).all().item():
        raise ValueError("Nonfinite weights")
    if type(row_chunk) is not int or row_chunk <= 0:
        raise ValueError("row_chunk must be positive")
    n, k = weight.shape
    groups = (k + group_size - 1) // group_size
    pad = groups * group_size - k
    h, upper = _prepare_hessian(hessian, groups, group_size, weight.device, damping)
    # Original (not group-normalized) input second moments for diagonal
    # calibration, so the baseline is identical to the existing method.
    importance = hessian.diagonal(dim1=-2, dim2=-1).reshape(-1)[:k].to(
        device=weight.device, dtype=torch.float32)
    packed = torch.empty((n, groups * group_size // 2), device=weight.device, dtype=torch.uint8)
    scales = torch.empty((n, groups), device=weight.device, dtype=torch.float32)
    # Aggregate normalized block loss and number of selected GPTQ groups.
    totals = torch.zeros(3, device=weight.device, dtype=torch.float64)

    for start in range(0, n, row_chunk):
        end = min(n, start + row_chunk)
        original = weight[start:end]
        rows = end - start
        w = F.pad(original.float(), (0, pad)).reshape(rows, groups, group_size)
        w = w.transpose(0, 1).contiguous()  # [G,N,group_size]

        def unpack(p, s):
            q = unpack_int4(p).reshape(rows, groups, group_size).transpose(0, 1)
            return q.contiguous(), s.transpose(0, 1).contiguous()

        def loss(q, s):
            dq = (q.float() * s.unsqueeze(-1)).to(weight.dtype).float()
            error = w - dq
            return ((torch.bmm(error, h) * error).sum(-1)).clamp_min(0)

        base_q, base_s = unpack(*quantize_groupwise_int4(original, group_size))
        diag_q, diag_s = unpack(*quantize_calibrated_int4(original, importance, group_size))
        base_loss = loss(base_q, base_s)
        diag_loss = loss(diag_q, diag_s)
        better = diag_loss < base_loss
        initial_q = torch.where(better.unsqueeze(-1), diag_q, base_q)
        initial_s = torch.where(better, diag_s, base_s)
        initial_loss = torch.minimum(diag_loss, base_loss)

        work = w.clone()
        candidate = torch.empty_like(initial_q)
        for i in range(group_size):
            col = work[:, :, i]
            code = (col / initial_s).round().clamp(-7, 7)
            # Never encode nonzero values in the final group's padding.
            if pad and i >= group_size - pad:
                code[-1].zero_()
            candidate[:, :, i] = code.to(torch.int8)
            dq = (code * initial_s).to(weight.dtype).float()
            if i + 1 < group_size:
                err = (col - dq) / upper[:, i, i, None]
                work[:, :, i+1:].sub_(err.unsqueeze(-1) * upper[:, None, i, i+1:])

        candidate_loss = loss(candidate, initial_s)
        use = torch.isfinite(candidate_loss) & (candidate_loss < initial_loss)
        final_q = torch.where(use.unsqueeze(-1), candidate, initial_q)
        final_q = final_q.transpose(0, 1).reshape(rows, -1)
        low = (final_q[:, 0::2].to(torch.int16) & 15).to(torch.uint8)
        high = (final_q[:, 1::2].to(torch.int16) & 15).to(torch.uint8)
        packed[start:end] = low | (high << 4)
        scales[start:end] = initial_s.transpose(0, 1)
        totals[0] += initial_loss.sum(dtype=torch.float64)
        totals[1] += torch.where(use, candidate_loss, initial_loss).sum(dtype=torch.float64)
        totals[2] += use.sum()
    before, after, selected = totals.tolist()
    if not all(math.isfinite(v) for v in (before, after, selected)):
        raise RuntimeError("Nonfinite reconstruction diagnostics")
    return packed.contiguous(), scales.contiguous(), {
        "normalized_block_loss_before_compensation": before,
        "normalized_block_loss_after_compensation": after,
        "compensated_row_groups": int(selected),
        "total_row_groups": n * groups,
    }


@torch.no_grad()
def convert_gptq_model(model, hessians, group_size=64, damping=0.01,
                       row_chunk=1024, progress=None):
    """Convert all seven projections per layer, preserving all other weights."""
    validate_group_size(group_size)
    expected = {key for key, _, _ in projections(model)}
    if not expected or set(hessians) != expected:
        raise ValueError("Hessians must match all decoder projections")
    report = {"projections": 0, "compensated_row_groups": 0, "total_row_groups": 0,
              "normalized_block_loss_before_compensation": 0.0,
              "normalized_block_loss_after_compensation": 0.0}
    for key, layer, old in projections(model):
        p, s, diag = quantize_gptq_int4(old.weight, hessians[key], group_size,
                                        damping, row_chunk)
        parent, leaf = key[1].rsplit(".", 1)
        setattr(layer.get_submodule(parent), leaf,
                Int4Linear(p, s, old.in_features, group_size, old.bias))
        report["projections"] += 1
        for name, value in diag.items():
            report[name] += value
        if progress is not None:
            progress(key, dict(report))
        del old
    return report
