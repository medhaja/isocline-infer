
import torch

from isocline_infer.models.weight_loader import load_model


@torch.inference_mode()
def test_cuda_graph_dynamic_inputs():

    model = load_model(
        "models/qwen-0.5b"
    )

    static_input = torch.zeros(
        (1, 1),
        device="cuda",
        dtype=torch.long
    )

    # Warm up on a separate stream.
    stream = torch.cuda.Stream()

    stream.wait_stream(
        torch.cuda.current_stream()
    )

    with torch.cuda.stream(stream):

        for _ in range(10):

            model(
                static_input,
                last_token_only=True
            )

    torch.cuda.current_stream().wait_stream(
        stream
    )

    torch.cuda.synchronize()

    # Capture once.
    graph = torch.cuda.CUDAGraph()

    with torch.cuda.graph(graph):

        static_output = model(
            static_input,
            last_token_only=True
        )

    previous_output = None

    for token_id in [100, 200, 300, 400]:

        new_input = torch.tensor(
            [[token_id]],
            device="cuda"
        )

        expected = model(
            new_input,
            last_token_only=True
        )

        # Update data, not memory address.
        static_input.copy_(new_input)

        graph.replay()

        torch.cuda.synchronize()

        actual = static_output.clone()

        torch.testing.assert_close(

            actual,

            expected,

            atol=1e-2,

            rtol=1e-2
        )

        if previous_output is not None:

            assert not torch.equal(
                actual,
                previous_output
            )

        previous_output = actual

        print(
            f"Token {token_id}: "
            f"Graph output matches eager"
        )
