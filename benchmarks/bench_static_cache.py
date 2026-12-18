
import gc
import time
import statistics

import torch

from isocline_infer.models.weight_loader import load_model
from isocline_infer.engine.executor import ModelExecutor
from isocline_infer.engine.static_executor import StaticModelExecutor


PROMPT_LENGTHS = [
    32, 128, 256, 512, 1024, 2048
]

DECODE_STEPS = 64

TRIALS = 5


def select_capacity(required):

    for capacity in [
        128, 256, 512, 1024, 2048, 4096
    ]:

        if required <= capacity:
            return capacity

    raise ValueError(
        "No suitable cache capacity"
    )


@torch.inference_mode()
def capture_graph(executor, prompt):

    static_input = torch.zeros(

        (1, 1),

        device=executor.device,

        dtype=torch.long
    )

    executor.prefill(prompt)

    stream = torch.cuda.Stream()

    stream.wait_stream(
        torch.cuda.current_stream()
    )

    with torch.cuda.stream(stream):

        for _ in range(5):

            executor.decode_core(
                static_input
            )

    torch.cuda.current_stream().wait_stream(
        stream
    )

    torch.cuda.synchronize()

    executor.prefill(prompt)

    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()

    with torch.cuda.graph(graph):

        static_output = executor.decode_core(
            static_input
        )

    return graph, static_input, static_output


@torch.inference_mode()
def benchmark(
    mode,
    dynamic,
    static,
    prompt,
    continuation,
    graph_state=None
):

    torch.cuda.synchronize()

    prefill_start = time.perf_counter()

    if mode == "dynamic":

        _, cache = dynamic.prefill(prompt)

    else:

        static.prefill(prompt)

    torch.cuda.synchronize()

    prefill_ms = (

        (time.perf_counter() - prefill_start)

        * 1000
    )

    if mode == "graph":

        graph, static_input, static_output = (
            graph_state
        )

    torch.cuda.reset_peak_memory_stats()

    baseline_memory = (
        torch.cuda.memory_allocated()
    )

    start = time.perf_counter()

    for token in continuation:

        if mode == "dynamic":

            _, cache = dynamic.decode(
                token,
                cache
            )

        elif mode == "static":

            static.decode(token)

        else:

            static.cache.ensure_capacity(1)

            static_input.copy_(token)

            graph.replay()

            static.cache.advance_host(1)

        # Simulate sequential decode completion.
        # No sampling or token transfer to CPU.
        torch.cuda.synchronize()

    elapsed = time.perf_counter() - start

    steps = len(continuation)

    peak_extra = (

        torch.cuda.max_memory_allocated()

        - baseline_memory

    ) / 1024**2

    if mode == "dynamic":

        cache_mib = cache.memory_mib

        used_mib = cache_mib

    else:

        cache_mib = static.cache.memory_mib

        used_mib = (

            static.cache.used_memory_bytes

            / 1024**2
        )

    return {

        "prefill_ms": prefill_ms,

        "decode_ms": elapsed * 1000 / steps,

        "decode_tps": steps / elapsed,

        "cache_allocated_mib": cache_mib,

        "cache_used_mib": used_mib,

        "peak_decode_extra_mib": peak_extra
    }


def main():

    torch.manual_seed(42)

    model = load_model(
        "models/qwen-0.5b"
    )

    dynamic = ModelExecutor(model)

    for prompt_len in PROMPT_LENGTHS:

        capacity = select_capacity(
            prompt_len + DECODE_STEPS
        )

        prompt = torch.randint(

            0,

            model.config.vocab_size,

            (1, prompt_len),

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

        static = StaticModelExecutor(

            model,

            capacity=capacity
        )

        graph_state = capture_graph(
            static,
            prompt
        )

        modes = [
            "dynamic",
            "static",
            "graph"
        ]

        results = {
            mode: [] for mode in modes
        }

        # Warm up all execution paths.
        for mode in modes:

            benchmark(

                mode,

                dynamic,

                static,

                prompt,

                continuation[:4],

                graph_state
            )

        # Rotate measurement order.
        for trial in range(TRIALS):

            offset = trial % len(modes)

            order = (

                modes[offset:]

                + modes[:offset]
            )

            for mode in order:

                result = benchmark(

                    mode,

                    dynamic,

                    static,

                    prompt,

                    continuation,

                    graph_state
                )

                results[mode].append(result)

        medians = {}

        print(
            f"\nPrompt={prompt_len} | "
            f"Capacity={capacity}"
        )

        for mode in modes:

            medians[mode] = {

                key: statistics.median(
                    row[key]
                    for row in results[mode]
                )

                for key in results[mode][0]
            }

            print(f"\n{mode.upper()}")

            for key, value in medians[mode].items():

                print(
                    f"  {key}: {value:.3f}"
                )

        dynamic_tps = medians[
            "dynamic"
        ]["decode_tps"]

        static_tps = medians[
            "static"
        ]["decode_tps"]

        graph_tps = medians[
            "graph"
        ]["decode_tps"]

        print(
            f"\nStatic / Dynamic: "
            f"{static_tps / dynamic_tps:.2f}x"
        )

        print(
            f"Graph / Static: "
            f"{graph_tps / static_tps:.2f}x"
        )

        print(
            f"Graph / Dynamic: "
            f"{graph_tps / dynamic_tps:.2f}x"
        )

        # Release graph and associated allocations
        # before the next capacity experiment.
        del graph_state
        del static

        gc.collect()

        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
