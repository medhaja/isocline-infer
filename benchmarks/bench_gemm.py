
import torch


@torch.inference_mode()
def benchmark(m, n, k):

    a = torch.randn(
        m, k,
        device="cuda",
        dtype=torch.float16
    )

    b = torch.randn(
        k, n,
        device="cuda",
        dtype=torch.float16
    )

    c = torch.empty(
        m, n,
        device="cuda",
        dtype=torch.float16
    )

    for _ in range(20):
        torch.mm(a, b, out=c)

    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    iterations = 100

    start.record()

    for _ in range(iterations):
        torch.mm(a, b, out=c)

    end.record()

    torch.cuda.synchronize()

    elapsed_ms = (
        start.elapsed_time(end)
        / iterations
    )

    flops = 2 * m * n * k

    tflops = (
        flops
        / (elapsed_ms / 1000)
        / 1e12
    )

    print(
        f"M={m:4d} N={n:4d} K={k:4d} | "
        f"Latency={elapsed_ms:.4f} ms | "
        f"Performance={tflops:.3f} TFLOPS"
    )


if __name__ == "__main__":

    for m in [1, 8, 32, 128, 512, 1024]:

        benchmark(
            m=m,
            n=4864,
            k=896
        )

    benchmark(
        m=2048,
        n=2048,
        k=2048
    )
