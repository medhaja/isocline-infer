import pytest
import torch
import torch.nn.functional as F
from isocline_infer.kernels.fused_swiglu import load_extension

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

@pytest.fixture(scope="module")
def kernel():
    return load_extension()


def verify(kernel, gate, up):
    g0, u0 = gate.clone(), up.clone()
    actual = kernel.forward(gate, up)
    expected = F.silu(gate) * up
    assert actual.shape == gate.shape
    assert actual.dtype == gate.dtype
    assert actual.device == gate.device
    torch.testing.assert_close(actual, expected, atol=2e-3, rtol=2e-3)
    torch.testing.assert_close(gate, g0, atol=0, rtol=0)
    torch.testing.assert_close(up, u0, atol=0, rtol=0)


@pytest.mark.parametrize("rows", [1, 4, 8, 16, 32, 64, 128])
@pytest.mark.parametrize("width", [1536, 4864, 11008])
@torch.inference_mode()
def test_correctness(kernel, rows, width):
    torch.manual_seed(42)
    gate = torch.randn(rows, 1, width, device="cuda", dtype=torch.float16)
    verify(kernel, gate, torch.randn_like(gate))


@pytest.mark.parametrize("n,go,uo", [(4864, 1, 0), (4864, 0, 1), (4863, 0, 0)])
@torch.inference_mode()
def test_alignment(kernel, n, go, uo):
    gate = torch.randn(n + go, device="cuda", dtype=torch.float16)[go:]
    up = torch.randn(n + uo, device="cuda", dtype=torch.float16)[uo:]
    verify(kernel, gate, up)


@pytest.mark.parametrize("shape", [(0, 4864), (2, 0)])
@torch.inference_mode()
def test_empty(kernel, shape):
    gate = torch.empty(shape, device="cuda", dtype=torch.float16)
    verify(kernel, gate, torch.empty_like(gate))


@torch.inference_mode()
def test_extreme_finite_values(kernel):
    gate = torch.linspace(-100, 100, 4097, device="cuda", dtype=torch.float16)
    up = torch.linspace(2, -2, 4097, device="cuda", dtype=torch.float16)
    verify(kernel, gate, up)


@pytest.mark.parametrize("rows", [1, 16, 32])
@torch.inference_mode()
def test_graph(kernel, rows):
    gate = torch.randn(rows, 1, 4864, device="cuda", dtype=torch.float16)
    up = torch.randn_like(gate)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(10):
            kernel.forward(gate, up)
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = kernel.forward(gate, up)
    for _ in range(5):
        gate.copy_(torch.randn_like(gate))
        up.copy_(torch.randn_like(up))
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(actual, F.silu(gate) * up, atol=2e-3, rtol=2e-3)


@pytest.mark.parametrize("kind", ["dtype", "shape", "noncontiguous", "cpu"])
def test_invalid_input(kernel, kind):
    gate = torch.zeros(2, 8, device="cuda", dtype=torch.float16)
    up = torch.zeros_like(gate)
    if kind == "dtype": up = up.float()
    elif kind == "shape": up = up[:, :4].contiguous()
    elif kind == "noncontiguous": up = torch.zeros(8, 2, device="cuda", dtype=torch.float16).t()
    elif kind == "cpu": up = up.cpu()
    with pytest.raises(RuntimeError):
        kernel.forward(gate, up)
