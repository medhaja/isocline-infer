import statistics
import time

import torch

from isocline_infer.models.weight_loader import load_model
from isocline_infer.engine.prefix_executor import PrefixModelExecutor


PATH = "models/qwen-0.5b"

PREFIX_LENGTHS = [128, 512, 1024, 2048]

SUFFIX_LENGTH = 64

TRIALS = 5


@torch.inference_mode()
def measure(executor, tokens, request_id):

    state = executor.create_request(request_id)

    input_ids = torch.tensor(
        [tokens],
        device="cuda",
        dtype=torch.long
    )

    torch.cuda.synchronize()

    start = time.perf_counter()

    try:

        logits = executor.prefill(
            state,
            input_ids
        )

        # Include first-token greedy sampling.
        first_token = logits[:, -1].argmax(
            dim=-1
        ).item()

        elapsed_ms = (
            time.perf_counter() - start
        ) * 1000

        return {
            "ttft_ms": elapsed_ms,
            "reused_tokens": executor.last_hit_tokens,
            "first_token": first_token
        }

    finally:

        if not state.closed:

            executor.release_request(state)


def main():

    model = load_model(PATH)

    executor = PrefixModelExecutor(
        model,
        num_blocks=1024,
        block_size=16
    )

    torch.manual_seed(42)

    for prefix_len in PREFIX_LENGTHS:

        common = torch.randint(
            0,
            model.config.vocab_size,
            (prefix_len,)
        ).tolist()

        seed_suffix = [10] * SUFFIX_LENGTH

        target_suffix = [20] * SUFFIX_LENGTH

        cold_results = []
        warm_results = []

        # General warm-up.
        measure(
            executor,
            common + target_suffix,
            "warmup"
        )

        for trial in range(TRIALS):

            # Cold cache, identical target prompt.
            executor.clear_prefix_cache()

            cold = measure(
                executor,
                common + target_suffix,
                f"cold-{trial}"
            )

            # Prime using a different suffix.
            executor.clear_prefix_cache()

            measure(
                executor,
                common + seed_suffix,
                f"prime-{trial}"
            )

            warm = measure(
                executor,
                common + target_suffix,
                f"warm-{trial}"
            )

            assert cold["reused_tokens"] == 0

            assert warm["reused_tokens"] == prefix_len

            cold_results.append(cold["ttft_ms"])
            warm_results.append(warm["ttft_ms"])

        cold_ms = statistics.median(cold_results)

        warm_ms = statistics.median(warm_results)

        print(f"\nPrefix length: {prefix_len}")

        print(
            "Total prompt tokens:",
            prefix_len + SUFFIX_LENGTH
        )

        print(f"Cold TTFT: {cold_ms:.3f} ms")
        print(f"Warm TTFT: {warm_ms:.3f} ms")

        print(
            f"TTFT speedup: {cold_ms / warm_ms:.3f}x"
        )

        print(
            f"Latency reduction: "
            f"{100 * (1 - warm_ms / cold_ms):.2f}%"
        )

        print(
            f"Prefix reuse: "
            f"{100 * prefix_len / (prefix_len + SUFFIX_LENGTH):.2f}%"
        )

    print("\nCache statistics:")
    print(executor.prefix.stats())

    executor.clear_prefix_cache()

    assert executor.cache.allocator.num_free == 1024


if __name__ == "__main__":
    main()