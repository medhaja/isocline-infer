
import statistics

import torch
import torch.nn.functional as F

from isocline_infer.models import normalization
from isocline_infer.models.normalization import RMSNorm


HIDDEN = 896
OPS = 49
WARMUP = 50
REPLAYS = 200
REPEATS = 7
BATCHES = [1, 4, 8, 16, 32, 64, 128]


def capture(fn):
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
        for _ in range(OPS):
            output = fn()

    return graph, output


def measure(graph):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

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


@torch.inference_mode()
def main():
    torch.manual_seed(42)

    normalization.initialize_native_rmsnorm()

    norm = RMSNorm(HIDDEN).cuda().half().eval()

    norm.weight.copy_(
        torch.rand_like(norm.weight) + 0.5
    )

    print("Isocline Infer RMSNorm integration benchmark")
    print("GPU:", torch.cuda.get_device_name(0))
    print("Operations per graph:", OPS)
    print("Latency unit: microseconds")
    print()

    for batch in BATCHES:
        x = torch.randn(
            batch, 1, HIDDEN,
            device="cuda",
            dtype=torch.float16,
        )

        graphs = {}
        outputs = {}

        # Actual Isocline Infer PyTorch fallback.
        normalization.NATIVE_RMSNORM_ENABLED = False

        graphs["original"], outputs["original"] = (
            capture(lambda: norm(x))
        )

        # PyTorch built-in RMSNorm.
        graphs["builtin"], outputs["builtin"] = (
            capture(
                lambda: F.rms_norm(
                    x,
                    (HIDDEN,),
                    norm.weight,
                    norm.eps,
                )
            )
        )

        # Actual Isocline Infer native dispatch.
        normalization.NATIVE_RMSNORM_ENABLED = True

        graphs["native"], outputs["native"] = (
            capture(lambda: norm(x))
        )

        # Verify correctness after changing input.
        x.copy_(torch.randn_like(x))

        expected = norm.forward_torch(x)

        for name, graph in graphs.items():
            graph.replay()
            torch.cuda.synchronize()

            torch.testing.assert_close(
                outputs[name],
                expected,
                atol=5e-3,
                rtol=5e-3,
            )

        for _ in range(WARMUP):
            for graph in graphs.values():
                graph.replay()

        torch.cuda.synchronize()

        timings = {
            name: []
            for name in graphs
        }

        names = list(graphs)

        for repeat in range(REPEATS):
            order = (
                names[repeat % 3:]
                + names[:repeat % 3]
            )

            for name in order:
                timings[name].append(
                    measure(graphs[name])
                )

        medians = {
            name: statistics.median(values)
            for name, values in timings.items()
        }

        original = medians["original"]
        builtin = medians["builtin"]
        native = medians["native"]

        print(
            f"Batch={batch:3d} | "
            f"Original={original:8.3f} us | "
            f"Builtin={builtin:8.3f} us | "
            f"Native={native:8.3f} us | "
            f"Speedup={original/native:.2f}x | "
            f"Saved={original-native:.3f} us | "
            f"PASS",
            flush=True,
        )

        del graphs, outputs

    print("Benchmark completed.")


if __name__ == "__main__":
    main()
