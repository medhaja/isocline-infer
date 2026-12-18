
import torch

from isocline_infer.models.attention import Attention


def benchmark(num_kv_heads, seq_len):

    device = "cuda"

    model = Attention(
        hidden_size=896,
        num_heads=14,
        num_kv_heads=num_kv_heads
    ).to(device).half().eval()

    x = torch.randn(
        1, seq_len, 896,
        device=device,
        dtype=torch.float16
    )

    with torch.inference_mode():

        # GPU warmup
        for _ in range(10):
            model(x)

        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

        baseline_memory = (
            torch.cuda.memory_allocated()
        )

        start = torch.cuda.Event(
            enable_timing=True
        )

        end = torch.cuda.Event(
            enable_timing=True
        )

        iterations = 50

        start.record()

        for _ in range(iterations):
            model(x)

        end.record()

        torch.cuda.synchronize()

        latency = (
            start.elapsed_time(end) / iterations
        )

        peak_memory = (
            torch.cuda.max_memory_allocated()
        )

        extra_memory = (
            peak_memory - baseline_memory
        ) / 1024**2

    print(
        f"KV heads: {num_kv_heads:2d} | "
        f"Sequence: {seq_len:4d} | "
        f"Latency: {latency:8.3f} ms | "
        f"Extra peak memory: {extra_memory:8.2f} MiB"
    )


if __name__ == "__main__":

    for seq_len in [128, 256, 512, 1024, 2048]:

        print(f"\nSequence length: {seq_len}")

        for kv_heads in [14, 2, 1]:

            benchmark(kv_heads, seq_len)
