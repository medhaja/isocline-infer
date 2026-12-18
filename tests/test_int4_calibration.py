import pytest
import torch

from isocline_infer.models.int4_quantization import Int4Linear, quantize_groupwise_int4, unpack_int4
from isocline_infer.models.int4_calibration import quantize_calibrated_int4


@pytest.mark.parametrize("group", [32, 64, 128])
@pytest.mark.parametrize("k", [7, 33, 129])
@pytest.mark.parametrize("weighted", [False, True])
def test_objective_and_layout(group, k, weighted):
    torch.manual_seed(42)
    w = torch.randn(5, k, dtype=torch.float16)
    imp = torch.linspace(0.05, 1, k) if weighted else None
    p, s = quantize_calibrated_int4(w, imp, group)
    p0, s0 = quantize_groupwise_int4(w, group)
    assert p.shape == p0.shape and s.shape == s0.shape
    assert p.dtype == torch.uint8 and s.dtype == torch.float32
    assert torch.isfinite(s).all() and (s > 0).all()
    assert (unpack_int4(p)[:, k:] == 0).all()
    a = Int4Linear(p, s, k, group).dequantize().float()
    b = Int4Linear(p0, s0, k, group).dequantize().float()
    i = torch.ones(k) if imp is None else imp
    # Check per-group objective, not just aggregate.
    for start in range(0, k, group):
        sl = slice(start, start + group)
        err = ((w.float()[:, sl] - a[:, sl]).square() * i[sl]).sum(dim=1)
        base = ((w.float()[:, sl] - b[:, sl]).square() * i[sl]).sum(dim=1)
        assert (err <= base + 1e-5).all()


def test_zero_weights_and_zero_importance():
    w = torch.zeros(3, 33, dtype=torch.float16)
    p, s = quantize_calibrated_int4(w, torch.zeros(33), 32)
    assert (p == 0).all()
    assert (s == 1).all()


@pytest.mark.parametrize("imp", [torch.ones(5), torch.full((33,), -1.), torch.full((33,), float("nan"))])
def test_invalid_importance(imp):
    with pytest.raises(ValueError, match="[Ii]mportance"):
        quantize_calibrated_int4(torch.ones(2, 33, dtype=torch.float16), imp)
