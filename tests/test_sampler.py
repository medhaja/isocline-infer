
import pytest
import torch

from isocline_infer.engine.sampler import sample


def test_greedy():

    logits = torch.tensor(
        [[1., 3., 2.]],
        device="cuda"
    )

    token = sample(
        logits,
        temperature=0
    )

    assert token.item() == 1


def test_top_k_one():

    logits = torch.randn(
        32, 100,
        device="cuda"
    )

    actual = sample(
        logits,
        top_k=1
    )

    expected = logits.argmax(
        dim=-1,
        keepdim=True
    )

    torch.testing.assert_close(
        actual, expected
    )


def test_top_k_filtering():

    logits = torch.tensor(
        [[1., 2., 3., 4.]],
        device="cuda"
    ).repeat(128, 1)

    tokens = sample(
        logits,
        top_k=2
    )

    assert set(
        tokens.flatten().tolist()
    ).issubset({2, 3})


def test_top_p():

    logits = torch.tensor(
        [[10., 1., 0.]],
        device="cuda"
    ).repeat(128, 1)

    tokens = sample(
        logits,
        top_p=0.5
    )

    assert torch.all(tokens == 0)


def test_batch_shape():

    logits = torch.randn(
        8, 256,
        device="cuda"
    )

    tokens = sample(logits)

    assert tokens.shape == (8, 1)


def test_seeded_sampling():

    logits = torch.randn(
        8, 256,
        device="cuda"
    )

    g1 = torch.Generator(
        device="cuda"
    ).manual_seed(42)

    g2 = torch.Generator(
        device="cuda"
    ).manual_seed(42)

    a = sample(logits, generator=g1)

    b = sample(logits, generator=g2)

    torch.testing.assert_close(a, b)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"temperature": -1},
        {"top_k": -1},
        {"top_p": 0},
        {"top_p": 1.5}
    ]
)
def test_invalid_arguments(kwargs):

    logits = torch.randn(1, 100)

    with pytest.raises(ValueError):

        sample(logits, **kwargs)
