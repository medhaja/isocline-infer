
import statistics

import torch
import torch.nn.functional as F

from isocline_infer.kernels.rmsnorm import load_extension


EPS = 1e-6
WARMUP = 50
REPEATS = 5
REPLAYS = 200

BATCH_SIZES = [1, 4, 16, 32, 128]
HIDDEN_SIZES = [896, 4096]
OPS_PER_GRAPH = [1, 16, 64, 128]


def reference(x, weight):
    xf = x.float()

    result = xf * torch.rsqrt(
        xf.square().mean(
            dim=-1,
            keepdim=True,
        ) + EPS
    )

    return (result * weight.float()).to(x.dtype)


def capture_graph(fn, operations):
    stream = torch.cuda.Stream()

    stream.wait_stream(
        torch.cuda.current_stream()
    )

    with torch.cuda.stream(stream):
        for _ in range(WARMUP):
            fn()

    torch.cuda.current_stream().wait_stream(
        stream
    )

    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()

    with torch.cuda.graph(graph):
        for _ in range(operations):
            output = fn()

    return graph, output


def verify_replay(graph, output, x, weight):
    # Change the static input after capture.
    # This verifies that replay actually
    # executes the captured RMSNorm kernel.
    x.copy_(torch.randn_like(x))

    graph.replay()
    torch.cuda.synchronize()

    expected = reference(x, weight)

    torch.testing.assert_close(
        output,
        expected,
        atol=5e-3,
        rtol=5e-3,
    )


def measure(graph):
    start = torch.cuda.Event(
        enable_timing=True
    )

    end = torch.cuda.Event(
        enable_timing=True
    )

    start.record()

    for _ in range(REPLAYS):
        graph.replay()

    end.record()
    end.synchronize()

    return (
        start.elapsed_time(end)
        * 1000
        / REPLAYS
    )


def benchmark_pair(torch_graph, native_graph):
    for _ in range(WARMUP):
        torch_graph.replay()
        native_graph.replay()

    torch.cuda.synchronize()

    torch_times = []
    native_times = []

    # Alternate measurement order to reduce
    # systematic clock and temperature bias.
    for repeat in range(REPEATS):
        if repeat % 2 == 0:
            torch_times.append(
                measure(torch_graph)
            )
            native_times.append(
                measure(native_graph)
            )
        else:
            native_times.append(
                measure(native_graph)
            )
            torch_times.append(
                measure(torch_graph)
            )

    return (
        statistics.median(torch_times),
        statistics.median(native_times),
    )


@torch.inference_mode()
def main():
    torch.manual_seed(42)

    kernel = load_extension()

    print("=" * 100)
    print("Isocline Infer RMSNorm Benchmark V2")
    print("=" * 100)

    print("GPU:", torch.cuda.get_device_name(0))
    print("PyTorch:", torch.__version__)
    print("CUDA:", torch.version.cuda)
    print("Dtype: FP16")
    print("Latency: microseconds per operation")
    print()

    header = (
        f"{'Batch':>6} | "
        f"{'Hidden':>6} | "
        f"{'GraphOps':>8} | "
        f"{'Torch us':>10} | "
        f"{'Native us':>10} | "
        f"{'Speedup':>9} | "
        f"{'Verified':>8}"
    )

    print(header)
    print("-" * len(header))

    for hidden in HIDDEN_SIZES:
        for batch in BATCH_SIZES:

            x = torch.randn(
                batch,
                hidden,
                device="cuda",
                dtype=torch.float16,
            )

            weight = torch.randn(
                hidden,
                device="cuda",
                dtype=torch.float16,
            )

            def torch_fn():
                return F.rms_norm(
                    x,
                    (hidden,),
                    weight,
                    EPS,
                )

            def native_fn():
                return kernel.forward(
                    x,
                    weight,
                    EPS,
                )

            for operations in OPS_PER_GRAPH:

                tg, torch_output = capture_graph(
                    torch_fn,
                    operations,
                )

                ng, native_output = capture_graph(
                    native_fn,
                    operations,
                )

                verify_replay(
                    tg,
                    torch_output,
                    x,
                    weight,
                )

                verify_replay(
                    ng,
                    native_output,
                    x,
                    weight,
                )

                torch_total, native_total = (
                    benchmark_pair(tg, ng)
                )

                torch_us = (
                    torch_total / operations
                )

                native_us = (
                    native_total / operations
                )

                speedup = torch_us / native_us

                print(
                    f"{batch:6d} | "
                    f"{hidden:6d} | "
                    f"{operations:8d} | "
                    f"{torch_us:10.3f} | "
                    f"{native_us:10.3f} | "
                    f"{speedup:8.2f}x | "
                    f"{'PASS':>8}",
                    flush=True,
                )

                del tg, ng
                del torch_output, native_output

            print("-" * len(header))

    print("Benchmark completed.")


if __name__ == "__main__":
    main()
