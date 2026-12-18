
import torch

from isocline_infer.memory.dynamic_cache import DynamicKVCache


class ModelExecutor:

    def __init__(self, model):

        self.model = model

        self.device = next(
            model.parameters()
        ).device

    @torch.inference_mode()
    def prefill(self, input_ids):

        """
        Process the complete prompt.

        Input:  [B, T]
        Output: [B, 1, vocab_size]
        Cache:  All prompt positions
        """

        if input_ids.ndim != 2:
            raise ValueError("Expected [B, T]")

        logits, cache = self.model(

            input_ids,

            last_token_only=True,

            use_cache=True
        )

        return logits, cache

    @torch.inference_mode()
    def decode(
        self,
        input_ids,
        cache: DynamicKVCache
    ):

        """
        Process exactly one new token.

        Input:  [B, 1]
        Output: [B, 1, vocab_size]
        Cache:  Previous context + new token
        """

        if (
            input_ids.ndim != 2
            or input_ids.shape[1] != 1
        ):

            raise ValueError(
                "Decode requires shape [B, 1]"
            )

        if cache.seq_len == 0:

            raise ValueError(
                "Prefill must run before decode"
            )

        if input_ids.shape[0] != cache.layers[0].key.shape[0]:

            raise ValueError(
                "Cache batch size mismatch"
            )

        logits, cache = self.model(

            input_ids,

            past_key_values=cache,

            last_token_only=True,

            use_cache=True
        )

        return logits, cache
