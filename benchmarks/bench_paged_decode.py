
import statistics
import time

import torch

from isocline_infer.models.weight_loader import load_model

from isocline_infer.engine.executor import ModelExecutor

from isocline_infer.engine.static_executor import (
    StaticModelExecutor
)

from isocline_infer.engine.paged_executor import (
    PagedModelExecutor
)


PROMPT_LENGTHS = [32, 128, 512, 1024, 2048]

DECODE_STEPS = 32

TRIALS = 3


@torch.inference_mode()
def benchmark(
    mode,
    executor,
    prompt,
    continuation
):

    state = None

    torch.cuda.synchronize()

    start = time.perf_counter()

    if mode == "dynamic":

        _, state = executor.prefill(prompt)

    elif mode == "static":

        executor.prefill(prompt)

    else:

        state = executor.create_request(
            "benchmark"
        )

        executor.prefill(
            state,
            prompt
        )

    torch.cuda.synchronize()

    prefill_ms = (
        time.perf_counter() - start
    ) * 1000

    torch.cuda.reset_peak_memory_stats()

    baseline = torch.cuda.memory_allocated()

    start = time.perf_counter()

    try:

        for token in continuation:

            if mode == "dynamic":

                _, state = executor.decode(
                    token,
                    state
                )

            elif mode == "static":

                executor.decode(token)

            else:

                executor.decode(
                    state,
                    token
                )

            torch.cuda.synchronize()

        elapsed = (
            time.perf_counter() - start
        )

        peak_extra = (

            torch.cuda.max_memory_allocated()

            - baseline

        ) / 1024**2

        if mode == "dynamic":

            assigned_mib = state.memory_mib

        elif mode == "static":

            assigned_mib = (
                executor.cache.memory_mib
            )

        else:

            assigned_mib = (

                executor.cache.stats()
                ["assigned_memory_mib"]
            )

        return {

            "prefill_ms": prefill_ms,

            "decode_tps": (
                len(continuation) / elapsed
            ),

            "decode_ms": (
                elapsed * 1000
                / len(continuation)
            ),

            "assigned_kv_mib": assigned_mib,

            "peak_extra_mib": peak_extra
        }

    finally:

        if mode == "paged":

            executor.release_request(state)


def main():

    torch.manual_seed(42)

    model = load_model(
        "models/qwen-0.5b"
    )

    executors = {

        "dynamic": ModelExecutor(model),

        "static": StaticModelExecutor(
            model,
            capacity=4096
        ),

        "paged": PagedModelExecutor(

            model,

            num_blocks=512,

            block_size=16
        )
    }

    modes = list(executors)

    for length in PROMPT_LENGTHS:

        prompt = torch.randint(

            0,

            model.config.vocab_size,

            (1, length),

            device="cuda"
        )

        continuation = [

            torch.randint(

                0,

                model.config.vocab_size,

                (1, 1),

                device="cuda"
            )

            for _ in range(DECODE_STEPS)
        ]

        for mode in modes:

            benchmark(

                mode,

                executors[mode],

                prompt,

                continuation[:4]
            )

        results = {
            mode: []
            for mode in modes
        }

        for trial in range(TRIALS):

            offset = trial % len(modes)

            order = (
                modes[offset:]
                + modes[:offset]
            )

            for mode in order:

                result = benchmark(

                    mode,

                    executors[mode],

                    prompt,

                    continuation
                )

                results[mode].append(result)

        print(f"\nPrompt: {length}")

        for mode in modes:

            print(f"\n{mode.upper()}")

            for key in results[mode][0]:

                value = statistics.median(

                    row[key]

                    for row in results[mode]
                )

                print(f"{key}: {value:.3f}")

    paged = executors["paged"]

    assert (
        paged.cache.allocator.num_used == 0
    )

    print("\nPaged GPU pool:")
    print(paged.cache.stats())


if __name__ == "__main__":
    main()
