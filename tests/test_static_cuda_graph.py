
import torch

from isocline_infer.models.weight_loader import load_model
from isocline_infer.engine.static_executor import StaticModelExecutor


@torch.inference_mode()
def test_static_cuda_graph_decode():

    model = load_model(
        "models/qwen-0.5b"
    )

    eager = StaticModelExecutor(
        model,
        capacity=512
    )

    captured = StaticModelExecutor(
        model,
        capacity=512
    )

    prompt = torch.tensor(

        [[1, 20, 30, 40]],

        device="cuda",

        dtype=torch.long
    )

    static_input = torch.zeros(

        (1, 1),

        device="cuda",

        dtype=torch.long
    )

    captured.prefill(prompt)

    # Warm up graph operations.
    stream = torch.cuda.Stream()

    stream.wait_stream(
        torch.cuda.current_stream()
    )

    with torch.cuda.stream(stream):

        for _ in range(5):

            captured.decode_core(
                static_input
            )

    torch.cuda.current_stream().wait_stream(
        stream
    )

    torch.cuda.synchronize()

    # Restore clean initial state before capture.
    captured.prefill(prompt)

    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()

    with torch.cuda.graph(graph):

        static_output = captured.decode_core(
            static_input
        )

    # Capture/warmup may affect GPU state.
    # Re-prefill after capture using the same
    # underlying cache allocations.
    captured.prefill(prompt)

    eager.prefill(prompt)

    key_ptr = captured.cache.keys.data_ptr()

    value_ptr = captured.cache.values.data_ptr()

    for token_id in [100, 200, 300, 400, 500]:

        token = torch.tensor(

            [[token_id]],

            device="cuda",

            dtype=torch.long
        )

        expected = eager.decode(token)

        captured.cache.ensure_capacity(1)

        static_input.copy_(token)

        graph.replay()

        # Python bookkeeping stays outside graph.
        captured.cache.advance_host(1)

        torch.cuda.synchronize()

        actual = static_output.clone()

        torch.testing.assert_close(

            actual,

            expected,

            atol=1e-2,

            rtol=1e-2
        )

        assert (

            captured.cache.position.item()

            == captured.cache.length

            == eager.cache.length
        )

        assert captured.cache.keys.data_ptr() == key_ptr

        assert captured.cache.values.data_ptr() == value_ptr

        length = captured.cache.length

        torch.testing.assert_close(

            captured.cache.keys[:, :, :, :length, :],

            eager.cache.keys[:, :, :, :length, :],

            atol=1e-2,

            rtol=1e-2
        )

        torch.testing.assert_close(

            captured.cache.values[:, :, :, :length, :],

            eager.cache.values[:, :, :, :length, :],

            atol=1e-2,

            rtol=1e-2
        )

        print(
            f"Token={token_id} | "
            f"Cache length={length} | "
            f"Graph decode matches eager"
        )
