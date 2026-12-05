
import torch


@torch.inference_mode()
def benchmark():

    size = 128 * 1024 * 1024

    x = torch.ones(
        size,
        device="cuda",
        dtype=torch.float32
    )

    y = torch.empty_like(x)

    iterations = 50

    # Warmup
    for _ in range(10):
        y.copy_(x)

    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    start.record()

    for _ in range(iterations):

        y.copy_(x)

    end.record()

    torch.cuda.synchronize()

    elapsed_seconds = (
        start.elapsed_time(end)
        / 1000
        / iterations
    )

    # Count both memory read and write.
    bytes_transferred = (
        2 * x.numel() * x.element_size()
    )

    bandwidth = (
        bytes_transferred
        / elapsed_seconds
        / 1e9
    )

    print(
        f"Tensor size: "
        f"{x.numel() * x.element_size() / 1024**2:.2f} MiB"
    )

    print(
        f"Copy latency: "
        f"{elapsed_seconds * 1000:.3f} ms"
    )

    print(
        f"Effective bandwidth: "
        f"{bandwidth:.2f} GB/s"
    )


if __name__ == "__main__":
    benchmark()
