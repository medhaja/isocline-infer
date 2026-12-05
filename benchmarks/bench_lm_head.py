
import torch
from torch import nn


def benchmark(head, hidden_states, last_only):

    iterations = 20

    with torch.inference_mode():

        x = (
            hidden_states[:, -1:, :]
            if last_only
            else hidden_states
        )

        for _ in range(5):
            head(x)

        torch.cuda.synchronize()

        torch.cuda.reset_peak_memory_stats()

        baseline = torch.cuda.memory_allocated()

        start = torch.cuda.Event(
            enable_timing=True
        )

        end = torch.cuda.Event(
            enable_timing=True
        )

        start.record()

        for _ in range(iterations):
            head(x)

        end.record()

        torch.cuda.synchronize()

        latency = (
            start.elapsed_time(end) / iterations
        )

        memory = (
            torch.cuda.max_memory_allocated()
            - baseline
        ) / 1024**2

    mode = "Last token" if last_only else "Full"

    print(
        f"{mode:12} | "
        f"Latency: {latency:.3f} ms | "
        f"Extra memory: {memory:.2f} MiB"
    )


def main():

    head = nn.Linear(
        896,
        151936,
        bias=False,
        device="cuda",
        dtype=torch.float16
    ).eval()

    for seq_len in [128, 512, 1024, 2048]:

        hidden_states = torch.randn(
            1, seq_len, 896,
            device="cuda",
            dtype=torch.float16
        )

        print(f"\nSequence length: {seq_len}")

        benchmark(
            head,
            hidden_states,
            last_only=False
        )

        benchmark(
            head,
            hidden_states,
            last_only=True
        )


if __name__ == "__main__":
    main()
