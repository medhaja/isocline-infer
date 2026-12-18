
import pytest
import torch
import torch.nn.functional as F

from isocline_infer.models import swiglu_activation as sw
from isocline_infer.models.mlp import SwiGLU


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA required",
)


@pytest.fixture(scope="module")
def kernel():
    return sw.initialize_fused_swiglu()


# ==============================================
# 1. Numerical parity
# ==============================================

@pytest.mark.parametrize(
    "shape",
    [
        (1, 1, 4864),
        (4, 1, 4864),
        (16, 1, 4864),
        (32, 1, 4864),
        (1, 128, 4864),
        (128, 4864),
    ],
)
@torch.inference_mode()
def test_swiglu_parity(monkeypatch, kernel, shape):

    torch.manual_seed(42)

    gate = torch.randn(
        shape,
        device="cuda",
        dtype=torch.float16,
    )

    up = torch.randn_like(gate)

    monkeypatch.setattr(
        sw,
        "FUSED_SWIGLU_ENABLED",
        True,
    )

    expected = F.silu(gate) * up

    actual = sw.swiglu_activation(gate, up)

    torch.testing.assert_close(
        actual,
        expected,
        atol=5e-3,
        rtol=5e-3,
    )


# ==============================================
# 2. Native kernel dispatch and FP32 fallback
# ==============================================

@torch.inference_mode()
def test_swiglu_dispatch(monkeypatch, kernel):

    calls = []

    class SpyKernel:

        def forward(self, *args):
            calls.append(1)
            return kernel.forward(*args)

    monkeypatch.setattr(
        sw,
        "_FUSED_KERNEL",
        SpyKernel(),
    )

    monkeypatch.setattr(
        sw,
        "FUSED_SWIGLU_ENABLED",
        True,
    )

    gate = torch.randn(
        4, 4864,
        device="cuda",
        dtype=torch.float16,
    )

    up = torch.randn_like(gate)

    sw.swiglu_activation(gate, up)

    assert len(calls) == 1

    # Verify FP32 fallback.

    gate_fp32 = gate.float()
    up_fp32 = up.float()

    actual = sw.swiglu_activation(
        gate_fp32,
        up_fp32,
    )

    expected = (
        gate_fp32 * torch.sigmoid(gate_fp32)
    ) * up_fp32

    assert len(calls) == 1

    torch.testing.assert_close(actual, expected)


# ==============================================
# 3. CUDA Graph capture and dynamic replay
# ==============================================

@torch.inference_mode()
def test_swiglu_graph(monkeypatch, kernel):

    monkeypatch.setattr(
        sw,
        "FUSED_SWIGLU_ENABLED",
        True,
    )

    gate = torch.randn(
        16, 1, 4864,
        device="cuda",
        dtype=torch.float16,
    )

    up = torch.randn_like(gate)

    stream = torch.cuda.Stream()

    stream.wait_stream(
        torch.cuda.current_stream()
    )

    with torch.cuda.stream(stream):

        for _ in range(10):
            sw.swiglu_activation(gate, up)

    torch.cuda.current_stream().wait_stream(
        stream
    )

    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()

    with torch.cuda.graph(graph):

        output = sw.swiglu_activation(
            gate,
            up,
        )

    for _ in range(10):

        gate.copy_(torch.randn_like(gate))
        up.copy_(torch.randn_like(up))

        graph.replay()

        torch.cuda.synchronize()

        expected = F.silu(gate) * up

        torch.testing.assert_close(
            output,
            expected,
            atol=5e-3,
            rtol=5e-3,
        )


# ==============================================
# 4. Actual MLP integration and numerical parity
# ==============================================

@pytest.mark.parametrize("batch_size", [1, 8, 32])
@torch.inference_mode()
def test_mlp_fused_parity(
    monkeypatch,
    kernel,
    batch_size,
):

    torch.manual_seed(42)

    mlp = SwiGLU(
        hidden_size=896,
        intermediate_size=4864,
    ).cuda().half().eval()

    x = torch.randn(
        batch_size,
        1,
        896,
        device="cuda",
        dtype=torch.float16,
    )

    # Original Isocline Infer MLP reference.

    gate = mlp.gate_proj(x)
    up = mlp.up_proj(x)

    activated = gate * torch.sigmoid(gate)
    combined = activated * up

    expected = mlp.down_proj(combined)

    # Verify feature flag disabled.

    monkeypatch.setattr(
        sw,
        "FUSED_SWIGLU_ENABLED",
        False,
    )

    fallback = mlp(x)

    torch.testing.assert_close(
        fallback,
        expected,
        atol=0,
        rtol=0,
    )

    # Verify native kernel is actually invoked.

    calls = []

    class SpyKernel:

        def forward(self, *args):
            calls.append(1)
            return kernel.forward(*args)

    monkeypatch.setattr(
        sw,
        "_FUSED_KERNEL",
        SpyKernel(),
    )

    monkeypatch.setattr(
        sw,
        "FUSED_SWIGLU_ENABLED",
        True,
    )

    actual = mlp(x)

    torch.cuda.synchronize()

    assert len(calls) == 1

    error = (
        actual.float() - expected.float()
    ).abs()

    print(
        f"\nBatch={batch_size} | "
        f"Max Error={error.max().item():.8f} | "
        f"Mean Error={error.mean().item():.8f}"
    )

    torch.testing.assert_close(
        actual,
        expected,
        atol=5e-3,
        rtol=5e-3,
    )
