
import gc

import torch
import torch.nn.functional as F

from transformers import AutoModelForCausalLM

from isocline_infer.models.weight_loader import load_model
from isocline_infer.models.tokenizer import Tokenizer


MODEL_PATH = "models/qwen-0.5b"


def test_reference_model():

    tokenizer = Tokenizer(MODEL_PATH)

    prompts = [
        "The capital of India is",
        "Python is a programming language",
        "The result of 2 + 2 is",
        "GPU memory management is important",
        "Once upon a time"
    ]

    inputs = [

        torch.tensor(
            [tokenizer.encode(prompt)],
            device="cuda"
        )

        for prompt in prompts
    ]

    # Run Isocline Infer first.
    ours = load_model(MODEL_PATH)

    actual_outputs = []

    with torch.inference_mode():

        for input_ids in inputs:

            logits = ours(input_ids)

            actual_outputs.append(
                logits.float().cpu()
            )

    # Release Isocline Infer before loading HF.
    del ours

    gc.collect()
    torch.cuda.empty_cache()

    reference = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        torch_dtype=torch.float16,
        attn_implementation="eager",
        local_files_only=True
    ).cuda().eval()

    with torch.inference_mode():

        for prompt, input_ids, actual in zip(
            prompts,
            inputs,
            actual_outputs
        ):

            expected = reference(
                input_ids,
                use_cache=False
            ).logits.float().cpu()

            diff = (actual - expected).abs()

            mae = diff.mean().item()

            max_error = diff.max().item()

            cosine = F.cosine_similarity(
                actual.flatten(),
                expected.flatten(),
                dim=0
            ).item()

            ours_top1 = actual[0, -1].argmax()

            ref_top1 = expected[0, -1].argmax()

            ours_top5 = set(
                actual[0, -1].topk(5).indices.tolist()
            )

            ref_top5 = set(
                expected[0, -1].topk(5).indices.tolist()
            )

            overlap = len(
                ours_top5 & ref_top5
            )

            print("\nPrompt:", prompt)

            print("Mean absolute error:", mae)

            print("Maximum absolute error:", max_error)

            print("Cosine similarity:", cosine)

            print(
                "Top-1 match:",
                ours_top1.item() == ref_top1.item()
            )

            print("Top-5 overlap:", overlap, "/ 5")

            assert torch.isfinite(actual).all()

            # Initial FP16 acceptance thresholds.
            assert mae < 0.15

            assert cosine > 0.999

            assert overlap >= 4
