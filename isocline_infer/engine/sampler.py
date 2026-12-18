
import torch


@torch.inference_mode()
def sample(
    logits,
    temperature=1.0,
    top_k=0,
    top_p=1.0,
    generator=None
):
    """
    logits: [batch, vocab_size]

    Returns: [batch, 1]
    """

    if temperature < 0:
        raise ValueError(
            "Temperature must be non-negative"
        )

    if top_k < 0:
        raise ValueError(
            "top_k must be non-negative"
        )

    if not 0 < top_p <= 1:
        raise ValueError(
            "top_p must be in (0, 1]"
        )

    logits = logits.float()

    # Greedy decoding.
    if temperature == 0:

        return logits.argmax(
            dim=-1,
            keepdim=True
        )

    # Temperature scaling.
    logits = logits / temperature

    # Top-k filtering.
    if top_k > 0:

        k = min(top_k, logits.shape[-1])

        values, indices = torch.topk(
            logits, k, dim=-1
        )

        filtered = torch.full_like(
            logits, float("-inf")
        )

        logits = filtered.scatter(
            -1, indices, values
        )

    # Top-p filtering.
    if top_p < 1.0:

        sorted_logits, sorted_indices = (
            torch.sort(
                logits,
                descending=True,
                dim=-1
            )
        )

        sorted_probs = torch.softmax(
            sorted_logits,
            dim=-1
        )

        cumulative_probs = (
            sorted_probs.cumsum(dim=-1)
        )

        remove = cumulative_probs > top_p

        # Keep the first token crossing
        # the probability threshold.
        remove[..., 1:] = (
            remove[..., :-1].clone()
        )

        remove[..., 0] = False

        sorted_logits = sorted_logits.masked_fill(
            remove,
            float("-inf")
        )

        logits = torch.full_like(
            logits,
            float("-inf")
        ).scatter(
            -1,
            sorted_indices,
            sorted_logits
        )

    probabilities = torch.softmax(
        logits,
        dim=-1
    )

    return torch.multinomial(
        probabilities,
        num_samples=1,
        generator=generator
    )
