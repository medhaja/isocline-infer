
import torch

from nanoserve.models.weight_loader import load_model
from nanoserve.models.tokenizer import Tokenizer


model_path = "models/qwen-0.5b"

model = load_model(model_path)

tokenizer = Tokenizer(model_path)

prompt = "The capital of India's capital is "

tokens = tokenizer.encode(prompt)

input_ids = torch.tensor(
    [tokens],
    device="cuda",
    dtype=torch.long
)

with torch.inference_mode():

    logits = model(
        input_ids,
        last_token_only=True
    )

    probabilities = torch.softmax(
        logits[0, -1].float(),
        dim=-1
    )

    values, indices = torch.topk(
        probabilities, k=10
    )

print("Prompt:", prompt)

print("\nTop 10 predicted tokens:")

for probability, token_id in zip(
    values.tolist(),
    indices.tolist()
):

    text = tokenizer.decode([token_id])

    print(
        f"{token_id:8d} | "
        f"{probability:8.4%} | "
        f"{repr(text)}"
    )
