
import csv
import gc
import statistics

import torch

from isocline_infer.models.weight_loader import load_model

from isocline_infer.models.tokenizer import Tokenizer

from isocline_infer.engine.graph_sampler import (
    SamplingConfig
)

from isocline_infer.engine.graph_executor import (
    CUDAGraphExecutor
)

from isocline_infer.engine.graph_generator import (
    GraphGenerator
)


MODEL_PATH = "models/qwen-0.5b"

PROMPT_LENGTHS = [
    32, 128, 512, 1024, 2048
]

OUTPUT_LENGTH = 128

TRIALS = 3

CAPACITY = 4096


def median(values):

    return statistics.median(values)


def main():

    model = load_model(MODEL_PATH)

    tokenizer = Tokenizer(MODEL_PATH)

    base = tokenizer.encode(

        "GPU inference requires efficient "

        "memory management and parallel execution. "
    )

    prompts = {}

    for length in PROMPT_LENGTHS:

        repetitions = (
            length // len(base) + 1
        )

        prompts[length] = (
            base * repetitions
        )[:length]

    greedy = SamplingConfig(
        temperature=0.0
    )

    stochastic = SamplingConfig(

        temperature=0.7,

        top_k=40,

        top_p=0.9
    )

    configurations = [

        ("eager", greedy, [1]),

        ("graph_model", greedy, [1]),

        ("graph_full", greedy, [1, 8, 32]),

        ("graph_full", stochastic, [8])
    ]

    rows = []

    for mode, config, polling_options in configurations:

        executor = CUDAGraphExecutor(

            model,

            capacity=CAPACITY,

            sampling_config=config,

            mode=mode
        )

        generator = GraphGenerator(
            executor,
            tokenizer
        )

        for length, prompt in prompts.items():

            for poll in polling_options:

                sampling = (

                    "greedy"

                    if config.temperature == 0

                    else "stochastic"
                )

                print(
                    f"\nMode={mode} | "
                    f"Sampling={sampling} | "
                    f"Prompt={length} | "
                    f"Poll={poll}",
                    flush=True
                )

                # Warm up this workload.
                generator.generate(

                    prompt,

                    max_new_tokens=8,

                    poll_interval=poll,

                    ignore_eos=True,

                    seed=42
                )

                results = []

                for trial in range(TRIALS):

                    result = generator.generate(

                        prompt,

                        max_new_tokens=OUTPUT_LENGTH,

                        poll_interval=poll,

                        ignore_eos=True,

                        seed=42 + trial
                    )

                    results.append(result)

                    print(
                        f"Trial {trial + 1}: "
                        f"{result.tokens_per_second:.2f} "
                        f"total tok/s | "
                        f"{result.decode_tokens_per_second:.2f} "
                        f"decode tok/s",
                        flush=True
                    )

                row = {

                    "mode": mode,

                    "sampling": sampling,

                    "prompt_tokens": length,

                    "output_tokens": OUTPUT_LENGTH,

                    "poll_interval": poll,

                    "capacity": CAPACITY,

                    "ttft_ms": median([
                        r.ttft_ms for r in results
                    ]),

                    "tpot_ms": median([
                        r.tpot_ms for r in results
                    ]),

                    "total_tps": median([
                        r.tokens_per_second
                        for r in results
                    ]),

                    "decode_tps": median([
                        r.decode_tokens_per_second
                        for r in results
                    ]),

                    "total_latency_ms": median([
                        r.total_latency_ms
                        for r in results
                    ]),

                    "capture_ms": executor.capture_ms,

                    "capture_count": executor.capture_count
                }

                rows.append(row)

                for key, value in row.items():

                    print(f"  {key}: {value}")

        del generator
        del executor

        gc.collect()

        torch.cuda.empty_cache()

    with open(
        "graph_generation_results.csv",
        "w",
        newline=""
    ) as file:

        writer = csv.DictWriter(

            file,

            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()

        writer.writerows(rows)

    print(
        "\nSaved graph_generation_results.csv"
    )


if __name__ == "__main__":
    main()
