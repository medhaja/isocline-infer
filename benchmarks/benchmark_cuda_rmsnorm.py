
import statistics

import torch
import torch.nn.functional as F

from isocline_infer.kernels.rmsnorm import load_extension


WARMUP = 100
ITERATIONS = 1000
REPEATS = 5
EPS = 1e-6

BATCH_SIZES = [1, 2, 4, 8, 16, 32, 64, 128]
HIDDEN_SIZES = [896, 1536, 2048, 4096]


def reference_rmsnorm(x, weight):
    x_fp32 = x.float()

    variance = x_fp32.square().mean(
        dim=-1,
        keepdim=True,
    )

    normalized = x_fp32 * torch.rsqrt(
        variance + EPS
    )

    return (normalized * weight.float()).to(x.dtype)


def torch_rmsnorm(x, weight):
    return F.rms_norm(
        x,
        (x.shape[-1],),
        weight,
        EPS,
    )


def benchmark(fn):
    for _ in range(WARMUP):
        fn()

    torch.cuda.synchronize()

    measurements = []

    for _ in range(REPEATS):
        start = torch.cuda.Event(
            enable_timing=True
        )

        end = torch.cuda.Event(
            enable_timing=True
        )

        start.record()

        for _ in range(ITERATIONS):
            fn()

        end.record()
        end.synchronize()

        latency_us = (
            start.elapsed_time(end)
            * 1000
            / ITERATIONS
        )

        measurements.append(latency_us)

    return statistics.median(measurements)


def capture_graph(fn):
    warmup_stream = torch.cuda.Stream()

    warmup_stream.wait_stream(
        torch.cuda.current_stream()
    )

    with torch.cuda.stream(warmup_stream):
        for _ in range(WARMUP):
            fn()

    torch.cuda.current_stream().wait_stream(
        warmup_stream
    )

    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()

    with torch.cuda.graph(graph):
        output = fn()

    return graph, output


def benchmark_graph(fn):
    graph, output = capture_graph(fn)

    latency = benchmark(graph.replay)

    return latency


def bandwidth_gbps(batch, hidden, latency_us):
    # Minimum logical tensor traffic:
    # input read + weight read + output write.
    element_size = 2

    bytes_transferred = (
        2 * batch * hidden + hidden
    ) * element_size

    return bytes_transferred / (
        latency_us * 1000
    )


@torch.inference_mode()
def main():
    kernel = load_extension()

    print("=" * 120)
    print("Isocline Infer Native CUDA RMSNorm Benchmark")
    print("=" * 120)

    print("GPU:", torch.cuda.get_device_name(0))
    print("PyTorch:", torch.__version__)
    print("CUDA:", torch.version.cuda)
    print("Data type: FP16")
    print("Latency unit: microseconds")
    print("Iterations:", ITERATIONS)
    print("Repeats:", REPEATS)
    print()

    header = (
        f"{'Batch':>6} | "
        f"{'Hidden':>6} | "
        f"{'Reference':>10} | "
        f"{'Torch':>10} | "
        f"{'Native':>10} | "
        f"{'TorchGraph':>10} | "
        f"{'NativeGraph':>11} | "
        f"{'Speedup':>8} | "
        f"{'GraphGain':>9} | "
        f"{'GB/s':>8}"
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

            reference = lambda: reference_rmsnorm(
                x, weight
            )

            native = lambda: kernel.forward(
                x, weight, EPS
            )

            pytorch = lambda: torch_rmsnorm(
                x, weight
            )

            ref_latency = benchmark(reference)
            torch_latency = benchmark(pytorch)
            native_latency = benchmark(native)

            torch_graph_latency = benchmark_graph(
                pytorch
            )

            native_graph_latency = benchmark_graph(
                native
            )

            speedup = (
                torch_latency / native_latency
            )

            graph_speedup = (
                torch_graph_latency
                / native_graph_latency
            )

            bandwidth = bandwidth_gbps(
                batch,
                hidden,
                native_graph_latency,
            )

            print(
                f"{batch:6d} | "
                f"{hidden:6d} | "
                f"{ref_latency:10.3f} | "
                f"{torch_latency:10.3f} | "
                f"{native_latency:10.3f} | "
                f"{torch_graph_latency:10.3f} | "
                f"{native_graph_latency:11.3f} | "
                f"{speedup:7.2f}x | "
                f"{graph_speedup:8.2f}x | "
                f"{bandwidth:8.2f}",
                flush=True,
            )

        print("-" * len(header))

    print("Benchmark completed.")


if __name__ == "__main__":
    main()
