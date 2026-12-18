
import csv
import gc
import statistics
import time

import torch

from transformers import AutoModelForCausalLM

from isocline_infer.models.tokenizer import Tokenizer

from isocline_infer.engine.graph_sampler import (
    SamplingConfig,
    graph_sample
)


MODEL_PATH = "models/qwen-0.5b"

PROMPT_LENGTHS = [
    32, 128, 512, 1024, 2048
]

OUTPUT_LENGTH = 128

TRIALS = 3

POLL_INTERVAL = 8


@torch.inference_mode()
def generate(
    model,
    tokenizer,
    prompt_tokens,
    output_length,
    poll_interval
):

    config = SamplingConfig(
        temperature=0.0
    )

    torch.cuda.synchronize()

    start = time.perf_counter()

    prompt = torch.tensor(

        [prompt_tokens],

        device="cuda",

        dtype=torch.long
    )

    outputs = model(

        input_ids=prompt,

        use_cache=True
    )

    cache = outputs.past_key_values

    next_token = graph_sample(

        outputs.logits[:, -1, :],

        config
    )

    # Persistent output history.
    history = torch.empty(

        output_length,

        device="cuda",

        dtype=torch.long
    )

    history[:1].copy_(
        next_token.flatten()
    )

    generated = history[:1].tolist()

    first_token_time = time.perf_counter()

    for i in range(1, output_length):

        outputs = model(

            input_ids=next_token,

            past_key_values=cache,

            use_cache=True
        )

        cache = outputs.past_key_values

        next_token = graph_sample(

            outputs.logits[:, -1, :],

            config
        )

        history[i:i+1].copy_(
            next_token.flatten()
        )

        if (
            i % poll_interval == 0

            or i == output_length - 1
        ):

            generated.extend(

                history[
                    len(generated):i+1
                ].tolist()
            )

    engine_end = time.perf_counter()

    tokenizer.decode(generated)

    end = time.perf_counter()

    decode_elapsed = (
        engine_end - first_token_time
    )

    return {

        "ttft_ms": (
            first_token_time - start
        ) * 1000,

        "tpot_ms": (
            decode_elapsed
            / max(1, output_length - 1)
        ) * 1000,

        "total_tps": (
            output_length / (end - start)
        ),

        "decode_tps": (

            (output_length - 1)
            / decode_elapsed

            if output_length > 1
            else 0
        ),

        "total_latency_ms": (
            end - start
        ) * 1000
    }


def main():

    tokenizer = Tokenizer(MODEL_PATH)

    base = tokenizer.encode(

        "GPU inference requires efficient "

        "memory management and parallel execution. "
    )

    rows = []

    for attention in ["eager", "sdpa"]:

        model = AutoModelForCausalLM.from_pretrained(

            MODEL_PATH,

            torch_dtype=torch.float16,

            local_files_only=True,

            attn_implementation=attention
        ).cuda().eval()

        for length in PROMPT_LENGTHS:

            tokens = (

                base * (length // len(base) + 1)

            )[:length]

            generate(

                model,

                tokenizer,

                tokens,

                8,

                POLL_INTERVAL
            )

            results = [

                generate(

                    model,

                    tokenizer,

                    tokens,

                    OUTPUT_LENGTH,

                    POLL_INTERVAL

                )

                for _ in range(TRIALS)
            ]

            row = {

                "mode": "huggingface_" + attention,

                "sampling": "greedy",

                "prompt_tokens": length,

                "output_tokens": OUTPUT_LENGTH,

                "poll_interval": POLL_INTERVAL
            }

            for key in results[0]:

                row[key] = statistics.median(

                    result[key]

                    for result in results
                )

            rows.append(row)

            print(row, flush=True)

        del model

        gc.collect()

        torch.cuda.empty_cache()

    with open(
        "hf_generation_results.csv",
        "w",
        newline=""
    ) as file:

        writer = csv.DictWriter(

            file,

            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()

        writer.writerows(rows)


if __name__ == "__main__":
    main()
