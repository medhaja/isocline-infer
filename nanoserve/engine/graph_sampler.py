
import math
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class SamplingConfig:

    temperature: float = 0.0
    top_k: int = 0
    top_p: float = 1.0

    def __post_init__(self):

        if not math.isfinite(self.temperature):
            raise ValueError("Invalid temperature")

        if self.temperature < 0:
            raise ValueError("Negative temperature")

        if self.top_k < 0:
            raise ValueError("Negative top_k")

        if not 0 < self.top_p <= 1:
            raise ValueError("Invalid top_p")


@torch.inference_mode()
def graph_sample(logits, config):
    """
    Input:  [B, vocab_size]
    Output: [B, 1]

    Sampling configuration remains fixed
    for the lifetime of a captured graph.
    """

    # Fast path for greedy decoding.
    if config.temperature == 0:

        return logits.argmax(
            dim=-1,
            keepdim=True
        )

    scores = logits.float()

    # Reduce vocabulary before sorting.
    if config.top_k > 0:

        k = min(
            config.top_k,
            scores.shape[-1]
        )

        scores, indices = torch.topk(
            scores,
            k,
            dim=-1,
            sorted=True
        )

    elif config.top_p < 1.0:

        scores, indices = torch.sort(
            scores,
            descending=True,
            dim=-1
        )

    else:

        indices = None

    # Subtract maximum before temperature scaling.
    scores = scores - scores.amax(
        dim=-1,
        keepdim=True
    )

    scores = scores / config.temperature

    probabilities = torch.softmax(
        scores,
        dim=-1
    )

    if config.top_p < 1.0:

        cumulative = probabilities.cumsum(
            dim=-1
        )

        # Keep the token that crosses top_p.
        remove = torch.cat(
            [
                torch.zeros_like(
                    cumulative[..., :1],
                    dtype=torch.bool
                ),
                cumulative[..., :-1] >= config.top_p
            ],
            dim=-1
        )

        probabilities = probabilities.masked_fill(
            remove,
            0.0
        )

        probabilities = probabilities / (
            probabilities.sum(
                dim=-1,
                keepdim=True
            )
        )

    cumulative = probabilities.cumsum(
        dim=-1
    )

    # Correct for floating-point rounding.
    cumulative[..., -1:] = 1.0

    random_values = torch.rand_like(
        cumulative[..., :1]
    )

    selected = (
        cumulative <= random_values
    ).sum(
        dim=-1,
        keepdim=True
    )

    selected = selected.clamp(
        max=cumulative.shape[-1] - 1
    )

    if indices is not None:

        selected = indices.gather(
            -1,
            selected
        )

    return selected
