
import statistics

import torch
import torch.nn.functional as F


HIDDEN_SIZE = 896
INTERMEDIATE_SIZE = 4864

BATCH_SIZES = [1, 4, 8, 16, 32, 64, 128]

OPS_PER_GRAPH = 32
REPLAYS = 200
REPEATS = 7


def capture_graph(fn):

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())

    with torch.cuda.stream(stream):
        for _ in range(10):
            fn()

    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()

    with torch.cuda.graph(graph):
        for _ in range(OPS_PER_GRAPH):
            output = fn()

    return graph, output


def measure(graph):

    for _ in range(20):
        graph.replay()

    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    start.record()

    for _ in range(REPLAYS):
        graph.replay()

    end.record()
    end.synchronize()

    elapsed_us = start.elapsed_time(end) * 1000

    return elapsed_us / (REPLAYS * OPS_PER_GRAPH)


@torch.inference_mode()
def benchmark(batch_size):

    x = torch.randn(
        batch_size,
        HIDDEN_SIZE,
        device="cuda",
        dtype=torch.float16,
    )

    gate_weight = torch.randn(
        INTERMEDIATE_SIZE,
        HIDDEN_SIZE,
        device="cuda",
        dtype=torch.float16,
    ) * 0.02

    up_weight = torch.randn_like(
        gate_weight
    ) * 0.02

    # Pack weights once, outside inference.
    packed_weight = torch.cat(
        [gate_weight, up_weight],
        dim=0,
    ).contiguous()

    def separate():
        gate = F.linear(x, gate_weight)
        up = F.linear(x, up_weight)
        return gate, up

    def fused():
        output = F.linear(x, packed_weight)

        gate, up = output.split(
            INTERMEDIATE_SIZE,
            dim=-1,
        )

        return gate, up

    separate_graph, separate_output = (
        capture_graph(separate)
    )

    fused_graph, fused_output = (
        capture_graph(fused)
    )

    separate_times = []
    fused_times = []

    # Alternate measurement order.
    for repeat in range(REPEATS):

        if repeat % 2 == 0:
            separate_times.append(
                measure(separate_graph)
            )
            fused_times.append(
                measure(fused_graph)
            )
        else:
            fused_times.append(
                measure(fused_graph)
            )
            separate_times.append(
                measure(separate_graph)
            )

    # Verify correctness across changing inputs.
    for _ in range(5):

        x.copy_(torch.randn_like(x))

        separate_graph.replay()
        fused_graph.replay()

        torch.cuda.synchronize()

        expected_gate, expected_up = separate_output
        actual_gate, actual_up = fused_output

        torch.testing.assert_close(
            actual_gate,
            expected_gate,
            atol=5e-3,
            rtol=5e-3,
        )

        torch.testing.assert_close(
            actual_up,
            expected_up,
            atol=5e-3,
            rtol=5e-3,
        )

    separate_us = statistics.median(
        separate_times
    )

    fused_us = statistics.median(
        fused_times
    )

    speedup = separate_us / fused_us

    print(
        f"{batch_size:>5} | "
        f"{separate_us:>12.3f} | "
        f"{fused_us:>10.3f} | "
        f"{speedup:>7.2f}x | "
        f"{separate_us - fused_us:>9.3f} | "
        f"PASS",
        flush=True,
    )

    print(
        f"      Gate contiguous: "
        f"{actual_gate.is_contiguous()} | "
        f"Stride: {actual_gate.stride()}",
        flush=True,
    )


def main():

    assert torch.cuda.is_available()

    torch.manual_seed(42)

    print(
        "GPU:",
        torch.cuda.get_device_name(0),
    )

    print("PyTorch:", torch.__version__)
    print("CUDA:", torch.version.cuda)

    print(
        "FP16 | "
        f"{OPS_PER_GRAPH} operations/graph | "
        f"{REPLAYS} replays | "
        f"{REPEATS} repeats"
    )

    print(
        "Batch | Separate us | "
        "Fused us | Speedup | "
        "Saved us | Verified"
    )

    for batch_size in BATCH_SIZES:

        benchmark(batch_size)

        torch.cuda.synchronize()
        torch.cuda.empty_cache()

    print("Benchmark completed.")


if __name__ == "__main__":
    main()
