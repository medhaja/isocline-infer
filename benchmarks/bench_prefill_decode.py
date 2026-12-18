
import time
import statistics

import torch

from isocline_infer.models.weight_loader import load_model
from isocline_infer.engine.executor import ModelExecutor


MODEL_PATH = "models/qwen-0.5b"

PROMPT_LENGTHS = [
    32, 128, 256, 512, 1024, 2048
]

OUTPUT_LENGTH = 32

TRIALS = 5


@torch.inference_mode()
def benchmark(
    model,
    executor,
    prompt,
    continuation,
    use_cache
):

    torch.cuda.synchronize()

    torch.cuda.reset_peak_memory_stats()

    baseline_memory = (
        torch.cuda.memory_allocated()
    )

    cache = None

    full_input = prompt

    step_latencies = []

    for step in range(continuation.shape[1]):

        torch.cuda.synchronize()

        start = time.perf_counter()

        if step == 0:

            if use_cache:

                logits, cache = executor.prefill(
                    prompt
                )

            else:

                logits = model(
                    prompt,
                    last_token_only=True
                )

        else:

            token = continuation[
                :, step-1:step
            ]

            if use_cache:

                logits, cache = executor.decode(
                    token,
                    cache
                )

            else:

                full_input = torch.cat(
                    [full_input, token],
                    dim=1
                )

                logits = model(
                    full_input,
                    last_token_only=True
                )

        torch.cuda.synchronize()

        elapsed = (
            time.perf_counter() - start
        )

        step_latencies.append(elapsed)

    total_time = sum(step_latencies)

    decode_times = step_latencies[1:]

    prefill_ms = step_latencies[0] * 1000

    decode_ms = (
        statistics.mean(decode_times) * 1000
    )

    peak_memory = (
        torch.cuda.max_memory_allocated()
        - baseline_memory
    ) / 1024**2

    return {

        "prefill_ms": prefill_ms,

        "decode_ms": decode_ms,

        "decode_tps": 1000 / decode_ms,

        "total_tps": (
            len(step_latencies) / total_time
        ),

        "cache_mib": (
            cache.memory_mib
            if cache is not None
            else 0
        ),

        "peak_extra_mib": peak_memory
    }


def median_result(results):

    return {

        key: statistics.median(
            result[key]
            for result in results
        )

        for key in results[0]
    }


def main():

    torch.manual_seed(42)

    model = load_model(MODEL_PATH)

    executor = ModelExecutor(model)

    for prompt_len in PROMPT_LENGTHS:

        prompt = torch.randint(

            0,

            model.config.vocab_size,

            (1, prompt_len),

            device="cuda"
        )

        continuation = torch.randint(

            0,

            model.config.vocab_size,

            (1, OUTPUT_LENGTH),

            device="cuda"
        )

        # Warm up both execution modes.
        for mode in [False, True]:

            benchmark(
                model,
                executor,
                prompt,
                continuation[:, :4],
                use_cache=mode
            )

        results = {
            False: [],
            True: []
        }

        # Alternate execution order to reduce
        # systematic warm-up/thermal bias.
        for trial in range(TRIALS):

            modes = (
                [False, True]
                if trial % 2 == 0
                else [True, False]
            )

            for mode in modes:

                result = benchmark(

                    model,

                    executor,

                    prompt,

                    continuation,

                    use_cache=mode
                )

                results[mode].append(result)

        uncached = median_result(
            results[False]
        )

        cached = median_result(
            results[True]
        )

        print(
            f"\nPrompt length: {prompt_len}"
        )

        for label, result in [

            ("Uncached", uncached),

            ("Cached", cached)
        ]:

            print(
                f"\n{label}:"
            )

            for key, value in result.items():

                print(
                    f"  {key}: {value:.3f}"
                )

        print(
            "\nDecode speedup:",
            round(
                cached["decode_tps"]
                / uncached["decode_tps"],
                3
            )
        )

        print(
            "Overall speedup:",
            round(
                cached["total_tps"]
                / uncached["total_tps"],
                3
            )
        )


if __name__ == "__main__":
    main()
