import pytest
import torch

from isocline_infer.kernels.fused_residual_rmsnorm import load_extension

EPS = 1e-6
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.fixture(scope="module")
def kernel():
    return load_extension()


def reference(x, residual, weight):
    summed = x + residual
    fp32 = summed.float()
    normalized = (fp32 * torch.rsqrt(fp32.square().mean(-1, keepdim=True) + EPS)).to(summed.dtype)
    return summed, normalized * weight


def assert_pair(actual, expected):
    for a, e in zip(actual, expected):
        assert a.shape == e.shape
        assert a.dtype == e.dtype
        assert a.device == e.device
    torch.testing.assert_close(actual[0], expected[0], atol=0, rtol=0)
    torch.testing.assert_close(actual[1], expected[1], atol=5e-3, rtol=5e-3)


@pytest.mark.parametrize("width", [895, 896, 897, 1024, 1536, 2048, 4096])
@pytest.mark.parametrize("rows", [1, 4, 16, 32, 128])
@torch.inference_mode()
def test_parity(kernel, width, rows):
    torch.manual_seed(42)
    x = torch.randn(rows, 1, width, device="cuda", dtype=torch.float16)
    residual = torch.randn_like(x)
    weight = torch.rand(width, device="cuda", dtype=x.dtype) + 0.5
    x0, r0, w0 = x.clone(), residual.clone(), weight.clone()
    actual = kernel.forward(x, residual, weight, EPS)
    assert_pair(actual, reference(x, residual, weight))
    assert torch.equal(x, x0) and torch.equal(residual, r0) and torch.equal(weight, w0)
    assert all(t.data_ptr() not in (x.data_ptr(), residual.data_ptr(), weight.data_ptr()) for t in actual)
    assert actual[0].data_ptr() != actual[1].data_ptr()


@pytest.mark.parametrize("which", ["x", "residual", "weight"])
@torch.inference_mode()
def test_unaligned(kernel, which):
    width, rows = 896, 4
    def alloc(shape, offset):
        n = 1
        for s in shape:
            n *= s
        return torch.randn(n + offset, device="cuda", dtype=torch.float16)[offset:].view(shape)
    x = alloc((rows, width), int(which == "x"))
    residual = alloc((rows, width), int(which == "residual"))
    weight = alloc((width,), int(which == "weight"))
    assert {"x": x, "residual": residual, "weight": weight}[which].data_ptr() % 4 != 0
    assert_pair(kernel.forward(x, residual, weight, EPS), reference(x, residual, weight))


@torch.inference_mode()
def test_empty(kernel):
    x = torch.empty(0, 896, device="cuda", dtype=torch.float16)
    w = torch.ones(896, device=x.device, dtype=x.dtype)
    assert_pair(kernel.forward(x, x, w, EPS), reference(x, x, w))


@torch.inference_mode()
def test_zero_residual_sum(kernel):
    x = torch.randn(4, 896, device="cuda", dtype=torch.float16)
    w = torch.ones(896, device=x.device, dtype=x.dtype)
    assert_pair(kernel.forward(x, -x, w, EPS), reference(x, -x, w))


@pytest.mark.parametrize("width", [895, 896, 4096])
@torch.inference_mode()
def test_graph_replay(kernel, width):
    x = torch.randn(16, 1, width, device="cuda", dtype=torch.float16)
    r = torch.randn_like(x)
    w = torch.rand(width, device=x.device, dtype=x.dtype) + 0.5
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(10):
            kernel.forward(x, r, w, EPS)
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        actual = kernel.forward(x, r, w, EPS)
    for _ in range(5):
        x.copy_(torch.randn_like(x))
        r.copy_(torch.randn_like(r))
        g.replay()
        assert_pair(actual, reference(x, r, w))


@torch.inference_mode()
def test_invalid_inputs(kernel):
    x = torch.zeros(4, 896, device="cuda", dtype=torch.float16)
    w = torch.ones(896, device=x.device, dtype=x.dtype)
    with pytest.raises(RuntimeError, match="FP16"):
        kernel.forward(x.float(), x.float(), w.float(), EPS)
    with pytest.raises(RuntimeError, match="shape mismatch"):
        kernel.forward(x, x[:2], w, EPS)
    with pytest.raises(RuntimeError, match="epsilon"):
        kernel.forward(x, x, w, 0.0)
