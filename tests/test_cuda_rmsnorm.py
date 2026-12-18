
import pytest
import torch

from isocline_infer.kernels.rmsnorm import load_extension


EPS = 1e-6


@pytest.fixture(scope="module")
def kernel():
    return load_extension()


def reference_rmsnorm(x, weight, eps=EPS):
    x_fp32 = x.float()

    variance = x_fp32.square().mean(
        dim=-1,
        keepdim=True,
    )

    normalized = x_fp32 * torch.rsqrt(
        variance + eps
    )

    return (normalized * weight.float()).to(x.dtype)


# ==================================================
# Test 1: Numerical correctness
# 24 test cases
# ==================================================

@pytest.mark.parametrize(
    "batch_size",
    [1, 2, 4, 8, 16, 32],
)
@pytest.mark.parametrize(
    "hidden_size",
    [896, 1536, 2048, 4096],
)
def test_rmsnorm_correctness(
    kernel,
    batch_size,
    hidden_size,
):
    torch.manual_seed(42)

    x = torch.randn(
        batch_size,
        hidden_size,
        device="cuda",
        dtype=torch.float16,
    )

    weight = torch.randn(
        hidden_size,
        device="cuda",
        dtype=torch.float16,
    )

    expected = reference_rmsnorm(
        x, weight, EPS
    )

    actual = kernel.forward(
        x, weight, EPS
    )

    torch.cuda.synchronize()

    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    assert actual.device == expected.device
    assert torch.isfinite(actual).all()

    error = (
        actual.float() - expected.float()
    ).abs()

    print(
        f"\nBatch={batch_size:2d} | "
        f"Hidden={hidden_size:4d} | "
        f"Max Error={error.max().item():.8f} | "
        f"Mean Error={error.mean().item():.8f}"
    )

    torch.testing.assert_close(
        actual,
        expected,
        atol=5e-3,
        rtol=5e-3,
    )


# ==================================================
# Test 2: Alignment and scalar fallback
# 10 test cases
# ==================================================

@pytest.mark.parametrize(
    "hidden_size",
    [895, 896, 897, 1024, 4096],
)
@pytest.mark.parametrize(
    "offset",
    [0, 1],
)
def test_rmsnorm_alignment(
    kernel,
    hidden_size,
    offset,
):
    torch.manual_seed(42)

    batch = 4

    storage = torch.randn(
        batch * hidden_size + offset,
        device="cuda",
        dtype=torch.float16,
    )

    x = storage[offset:].view(
        batch,
        hidden_size,
    )

    weight = torch.randn(
        hidden_size,
        device="cuda",
        dtype=torch.float16,
    )

    expected = reference_rmsnorm(
        x, weight, EPS
    )

    actual = kernel.forward(
        x, weight, EPS
    )

    torch.cuda.synchronize()

    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    assert torch.isfinite(actual).all()

    error = (
        actual.float() - expected.float()
    ).abs()

    aligned = x.data_ptr() % 4 == 0

    print(
        f"\nHidden={hidden_size:4d} | "
        f"Offset={offset} | "
        f"Aligned={aligned} | "
        f"Max Error={error.max().item():.8f}"
    )

    torch.testing.assert_close(
        actual,
        expected,
        atol=5e-3,
        rtol=5e-3,
    )
