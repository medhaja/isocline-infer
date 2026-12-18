
import torch
import time

from isocline_infer.models.weight_loader import load_model


@torch.inference_mode()
def main():

    model = load_model(
        "models/qwen-0.5b"
    )

    static_input = torch.randint(
        0,
        model.config.vocab_size,
        (1, 1),
        device="cuda"
    )

    iterations = 100

    # Warmup on a side stream.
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

    # Normal eager execution
    start = time.perf_counter()

    for _ in range(iterations):

        model(
            static_input,
            last_token_only=True
        )

    torch.cuda.synchronize()

    eager_ms = (
        (time.perf_counter() - start)
        * 1000 / iterations
    )

    # Capture CUDA graph.
    graph = torch.cuda.CUDAGraph()

    with torch.cuda.graph(graph):

        static_output = model(
            static_input,
            last_token_only=True
        )

    # Warmup graph replay.
    for _ in range(10):
        graph.replay()

    torch.cuda.synchronize()

    start = time.perf_counter()

    for _ in range(iterations):
        graph.replay()

    torch.cuda.synchronize()

    graph_ms = (
        (time.perf_counter() - start)
        * 1000 / iterations
    )

    print(f"Eager latency: {eager_ms:.3f} ms")
    print(f"Graph latency: {graph_ms:.3f} ms")

    print(
        f"Eager throughput: "
        f"{1000/eager_ms:.2f} iterations/sec"
    )

    print(
        f"Graph throughput: "
        f"{1000/graph_ms:.2f} iterations/sec"
    )

    print(
        f"CUDA graph speedup: "
        f"{eager_ms/graph_ms:.2f}x"
    )


if __name__ == "__main__":
    main()
