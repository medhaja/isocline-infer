
import torch

from isocline_infer.engine.graph_sampler import (
    SamplingConfig,
    graph_sample
)


def test_greedy():

    logits = torch.tensor(
        [[1.0, 5.0, 3.0]],
        device="cuda"
    )

    actual = graph_sample(
        logits,
        SamplingConfig()
    )

    assert actual.item() == 1


def test_top_k():

    logits = torch.tensor(
        [[1.0, 2.0, 3.0, 4.0]],
        device="cuda"
    ).repeat(512, 1)

    actual = graph_sample(
        logits,
        SamplingConfig(
            temperature=1.0,
            top_k=2
        )
    )

    assert set(
        actual.flatten().tolist()
    ).issubset({2, 3})


def test_top_p():

    logits = torch.tensor(
        [[10.0, 1.0, 0.0]],
        device="cuda"
    ).repeat(512, 1)

    actual = graph_sample(
        logits,
        SamplingConfig(
            temperature=1.0,
            top_p=0.5
        )
    )

    assert torch.all(actual == 0)


def test_sampling_distribution():

    logits = torch.log(
        torch.tensor(
            [[0.2, 0.3, 0.5]],
            device="cuda"
        )
    ).repeat(20000, 1)

    sampled = graph_sample(
        logits,
        SamplingConfig(temperature=1.0)
    )

    frequencies = torch.bincount(
        sampled.flatten(),
        minlength=3
    ).float()

    frequencies /= sampled.numel()

    expected = torch.tensor(
        [0.2, 0.3, 0.5],
        device="cuda"
    )

    torch.testing.assert_close(
        frequencies,
        expected,
        atol=0.02,
        rtol=0
    )


def test_cuda_graph_rng():

    logits = torch.zeros(
        (64, 128),
        device="cuda"
    )

    config = SamplingConfig(
        temperature=1.0
    )

    stream = torch.cuda.Stream()

    stream.wait_stream(
        torch.cuda.current_stream()
    )

    with torch.cuda.stream(stream):

        for _ in range(5):
            graph_sample(logits, config)

    torch.cuda.current_stream().wait_stream(
        stream
    )

    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()

    with torch.cuda.graph(graph):

        output = graph_sample(
            logits,
            config
        )

    graph.replay()

    first = output.clone()

    graph.replay()

    second = output.clone()

    # The captured RNG must generate fresh
    # random numbers on subsequent replays.
    assert not torch.equal(first, second)
