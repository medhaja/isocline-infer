
import gc
import time

import torch

from transformers import AutoModelForCausalLM

from isocline_infer.models.weight_loader import load_model
from isocline_infer.models.tokenizer import Tokenizer
from isocline_infer.engine.generator import Generator


MODEL_PATH = "models/qwen-0.5b"

PROMPT_LENGTHS = [32, 128, 256, 512]

OUTPUT_LENGTH = 32


def report(name, prompt_len, output_len, elapsed):

    print(
        f"{name:20} | "
        f"Prompt: {prompt_len:4d} | "
        f"Output: {output_len:3d} | "
        f"Latency: {elapsed:7.3f}s | "
        f"Throughput: "
        f"{output_len / elapsed:7.2f} tok/s"
    )


def clear_memory():

    gc.collect()

    torch.cuda.empty_cache()


def main():

    tokenizer = Tokenizer(MODEL_PATH)

    base_tokens = tokenizer.encode(
        "GPU inference requires efficient "
        "memory management and parallel execution. "
    )

    prompts = []

    for length in PROMPT_LENGTHS:

        repetitions = (
            length // len(base_tokens) + 1
        )

        tokens = (
            base_tokens * repetitions
        )[:length]

        prompts.append(tokens)

    # Stop-token handling disabled only for
    # fixed-length benchmarking.
    tokenizer.stop_token_ids = set()

    model = load_model(MODEL_PATH)

    engine = Generator(model, tokenizer)

    engine.generate(
        prompts[0],
        max_new_tokens=4
    )

    print("\nIsocline Infer baseline")

    for tokens in prompts:

        result = engine.generate(
            tokens,
            max_new_tokens=OUTPUT_LENGTH,
            temperature=0
        )

        report(
            "Isocline Infer no cache",
            len(tokens),
            result.generated_tokens,
            result.total_latency_ms / 1000
        )

    del engine
    del model

    clear_memory()

    hf = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        torch_dtype=torch.float16,
        attn_implementation="eager",
        local_files_only=True
    ).cuda().eval()

    for use_cache in [False, True]:

        print(f"\nHugging Face cache={use_cache}")

        with torch.inference_mode():

            for tokens in prompts:

                input_ids = torch.tensor(
                    [tokens],
                    device="cuda"
                )

                kwargs = dict(
                    do_sample=False,
                    use_cache=use_cache,
                    min_new_tokens=OUTPUT_LENGTH,
                    max_new_tokens=OUTPUT_LENGTH,
                    pad_token_id=(
                        tokenizer.tokenizer.eos_token_id
                    )
                )

                # Warmup.
                hf.generate(input_ids, **kwargs)

                torch.cuda.synchronize()

                start = time.perf_counter()

                output = hf.generate(
                    input_ids,
                    **kwargs
                )

                torch.cuda.synchronize()

                elapsed = (
                    time.perf_counter() - start
                )

                generated = (
                    output.shape[-1]
                    - input_ids.shape[-1]
                )

                report(
                    f"HF cache={use_cache}",
                    len(tokens),
                    generated,
                    elapsed
                )


if __name__ == "__main__":
    main()
