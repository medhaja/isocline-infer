
import torch

from isocline_infer.memory.static_cache import StaticKVCache


class StaticModelExecutor:

    def __init__(
        self,
        model,
        capacity=4096,
        batch_size=1
    ):

        self.model = model

        parameter = next(model.parameters())

        self.device = parameter.device
        self.dtype = parameter.dtype

        self.cache = StaticKVCache(

            config=model.config,

            batch_size=batch_size,

            capacity=capacity,

            device=self.device,

            dtype=self.dtype
        )

    def validate_input(self, input_ids):

        if input_ids.ndim != 2:

            raise ValueError(
                "Expected input shape [B, T]"
            )

        if input_ids.shape[0] != self.cache.batch_size:

            raise ValueError(
                "Incorrect batch size"
            )

        if input_ids.shape[1] == 0:

            raise ValueError(
                "Empty input sequence"
            )

        if input_ids.device != self.device:

            raise ValueError(
                "Input and model devices differ"
            )

        if input_ids.dtype != torch.long:

            raise ValueError(
                "Expected torch.long token IDs"
            )

    @torch.inference_mode()
    def prefill(self, input_ids):

        self.validate_input(input_ids)

        seq_len = input_ids.shape[1]

        if seq_len > self.cache.capacity:

            raise RuntimeError(
                "Prompt exceeds cache capacity"
            )

        # Start a new request.
        self.cache.reset()

        positions = self.cache.positions[
            :seq_len
        ]

        logits = self.model.forward_static(

            input_ids,

            cache=self.cache,

            positions=positions,

            is_prefill=True
        )

        self.cache.advance_gpu(seq_len)

        self.cache.advance_host(seq_len)

        return logits

    @torch.inference_mode()
    def decode_core(self, input_ids):

        """
        Low-level graph-compatible execution.

        Preconditions:
        - Shape is [B, 1].
        - Prefill already completed.
        - Sufficient cache capacity exists.
        - Caller manages host bookkeeping.

        No host synchronization or changing
        Python position counters.
        """

        logits = self.model.forward_static(

            input_ids,

            cache=self.cache,

            positions=self.cache.position,

            is_prefill=False
        )

        self.cache.advance_gpu(1)

        return logits

    @torch.inference_mode()
    def decode(self, input_ids):

        self.validate_input(input_ids)

        if input_ids.shape[1] != 1:

            raise ValueError(
                "Decode requires [B, 1]"
            )

        if self.cache.length == 0:

            raise RuntimeError(
                "Prefill must run before decode"
            )

        self.cache.ensure_capacity(1)

        logits = self.decode_core(
            input_ids
        )

        self.cache.advance_host(1)

        return logits

    def reset(self):

        self.cache.reset()
