
import pytest
import torch

from isocline_infer.models import normalization
from isocline_infer.models.normalization import RMSNorm


@pytest.fixture(scope="module")
def native_kernel():
    return normalization.initialize_native_rmsnorm()


@pytest.mark.parametrize(
    "shape",
    [
        (1, 1, 896),
        (1, 32, 896),
        (1, 128, 896),
        (4, 1, 896),
        (16, 1, 896),
        (32, 1, 896),
        (128, 896),
    ],
)
@torch.inference_mode()
def test_native_module_parity(
    monkeypatch,
    native_kernel,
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

    monkeypatch.setattr(
        normalization,
        "NATIVE_RMSNORM_ENABLED",
        False,
    )

    expected = norm(x)

    monkeypatch.setattr(
        normalization,
        "NATIVE_RMSNORM_ENABLED",
        True,
    )

    actual = norm(x)

    torch.cuda.synchronize()

    torch.testing.assert_close(
        actual,
        expected,
        atol=5e-3,
        rtol=5e-3,
    )

    error = (
        actual.float() - expected.float()
    ).abs()

    print(
        f"\nShape={shape} | "
        f"Max Error={error.max().item():.8f}"
    )


@torch.inference_mode()
def test_native_dispatch(
    monkeypatch,
    native_kernel,
):
    calls = []

    class SpyKernel:

        def forward(self, x, weight, eps):
            calls.append(1)

            return native_kernel.forward(
                x, weight, eps
            )

    monkeypatch.setattr(
        normalization,
        "_NATIVE_KERNEL",
        SpyKernel(),
    )

    monkeypatch.setattr(
        normalization,
        "NATIVE_RMSNORM_ENABLED",
        True,
    )

    norm = RMSNorm(896).cuda().half().eval()

    x = torch.randn(
        4, 896,
        device="cuda",
        dtype=torch.float16,
    )

    norm(x)

    assert len(calls) == 1

    # FP32 should use PyTorch fallback.
    norm = norm.float()
    norm(x.float())

    assert len(calls) == 1


@torch.inference_mode()
def test_native_cuda_graph(
    monkeypatch,
    native_kernel,
):
    monkeypatch.setattr(
        normalization,
        "NATIVE_RMSNORM_ENABLED",
        True,
    )

    norm = RMSNorm(896).cuda().half().eval()

    norm.weight.copy_(
        torch.rand_like(norm.weight) + 0.5
    )

    x = torch.randn(
        16, 1, 896,
        device="cuda",
        dtype=torch.float16,
    )

    stream = torch.cuda.Stream()

    stream.wait_stream(
        torch.cuda.current_stream()
    )

    with torch.cuda.stream(stream):
        for _ in range(10):
            norm(x)

    torch.cuda.current_stream().wait_stream(
        stream
    )

    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()

    with torch.cuda.graph(graph):
        output = norm(x)

    for _ in range(10):
        x.copy_(torch.randn_like(x))

        graph.replay()

        torch.cuda.synchronize()

        expected = norm.forward_torch(x)

        torch.testing.assert_close(
            output,
            expected,
            atol=5e-3,
            rtol=5e-3,
        )
