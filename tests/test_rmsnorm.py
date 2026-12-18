import torch
from isocline_infer.models.normalization import RMSNorm


def test_rmsnorm():

    x = torch.randn(
        2, 128, 896,
        device="cuda",
        dtype=torch.float16
    )

    ours = RMSNorm(896).cuda().half()

    reference = torch.nn.RMSNorm(
        896, eps=1e-6
    ).cuda().half()

    actual = ours(x)
    expected = reference(x)

    torch.testing.assert_close(
        actual,
        expected,
        atol=2e-3,
        rtol=2e-3
    )

    assert actual.shape == x.shape

    print("RMSNorm correctness test passed")