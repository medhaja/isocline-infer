
import pytest
import torch

from isocline_infer.models import residual_norm
from isocline_infer.models.normalization import RMSNorm


@pytest.fixture(scope="module")
def kernel():
    return residual_norm.initialize_fused_residual_rmsnorm()


@pytest.mark.parametrize(
    "shape",
    [
        (1, 1, 896),
        (4, 1, 896),
        (16, 1, 896),
        (32, 1, 896),
        (1, 128, 896),
        (128, 896),
    ],
)
@torch.inference_mode()
def test_fused_integration(
    monkeypatch,
    kernel,
    shape,
):
    torch.manual_seed(42)

    norm = RMSNorm(896).cuda().half().eval()

    norm.weight.copy_(
        torch.rand_like(norm.weight) + 0.5
    )

    x = torch.randn(
        shape,
        device="cuda",
        dtype=torch.float16,
    )

    residual = torch.randn_like(x)

    monkeypatch.setattr(
        residual_norm,
        "FUSED_RESIDUAL_RMSNORM_ENABLED",
        False,
    )

    expected_sum, expected_norm = (
        residual_norm.residual_rmsnorm(
            x, residual, norm
        )
    )

    monkeypatch.setattr(
        residual_norm,
        "FUSED_RESIDUAL_RMSNORM_ENABLED",
        True,
    )

    actual_sum, actual_norm = (
        residual_norm.residual_rmsnorm(
            x, residual, norm
        )
    )

    torch.testing.assert_close(
        actual_sum,
        expected_sum,
        atol=0,
        rtol=0,
    )

    torch.testing.assert_close(
        actual_norm,
        expected_norm,
        atol=5e-3,
        rtol=5e-3,
    )


@torch.inference_mode()
def test_fused_dispatch(
    monkeypatch,
    kernel,
):
    calls = []

    class SpyKernel:
        def forward(self, *args):
            calls.append(1)
            return kernel.forward(*args)

    monkeypatch.setattr(
        residual_norm,
        "_FUSED_KERNEL",
        SpyKernel(),
    )

    monkeypatch.setattr(
        residual_norm,
        "FUSED_RESIDUAL_RMSNORM_ENABLED",
        True,
    )

    norm = RMSNorm(896).cuda().half().eval()

    x = torch.randn(
        4, 896,
        device="cuda",
        dtype=torch.float16,
    )

    residual_norm.residual_rmsnorm(
        x, x, norm
    )

    assert len(calls) == 1

    # FP32 fallback
    norm = norm.float()

    residual_norm.residual_rmsnorm(
        x.float(), x.float(), norm
    )

    assert len(calls) == 1


@torch.inference_mode()
def test_fused_cuda_graph(
    monkeypatch,
    kernel,
):
    monkeypatch.setattr(
        residual_norm,
        "FUSED_RESIDUAL_RMSNORM_ENABLED",
        True,
    )

    norm = RMSNorm(896).cuda().half().eval()

    x = torch.randn(
        16, 1, 896,
        device="cuda",
        dtype=torch.float16,
    )

    residual = torch.randn_like(x)

    stream = torch.cuda.Stream()

    stream.wait_stream(
        torch.cuda.current_stream()
    )

    with torch.cuda.stream(stream):
        for _ in range(10):
            residual_norm.residual_rmsnorm(
                x, residual, norm
            )

    torch.cuda.current_stream().wait_stream(
        stream
    )

    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()

    with torch.cuda.graph(graph):
        summed, normalized = (
            residual_norm.residual_rmsnorm(
                x, residual, norm
            )
        )

    for _ in range(10):
        x.copy_(torch.randn_like(x))
        residual.copy_(
            torch.randn_like(residual)
        )

        graph.replay()
        torch.cuda.synchronize()

        expected_sum = residual + x

        expected_norm = norm.forward_torch(
            expected_sum
        )

        torch.testing.assert_close(
            summed,
            expected_sum,
            atol=0,
            rtol=0,
        )

        torch.testing.assert_close(
            normalized,
            expected_norm,
            atol=5e-3,
            rtol=5e-3,
        )
