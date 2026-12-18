
import torch

from isocline_infer.memory.paged_cache import (
    PagedKVCache
)


class PagedModelExecutor:

    def __init__(
        self,
        model,
        num_blocks=1024,
        block_size=16
    ):

        self.model = model

        param = next(model.parameters())

        self.device = param.device

        # ISOCLINE_INFER_INT8_KV_M3B
        from isocline_infer.memory.int8_paged_cache import create_paged_cache
        self.cache = create_paged_cache(

            config=model.config,

            num_blocks=num_blocks,

            block_size=block_size,

            device=param.device,

            dtype=param.dtype
        )

    def create_request(self, request_id):

        return self.cache.create_request(
            request_id
        )

    def validate_input(self, input_ids):

        if (
            input_ids.ndim != 2
            or input_ids.shape[0] != 1
            or input_ids.shape[1] == 0
        ):

            raise ValueError(
                "Expected nonempty [1, T] input"
            )

        if input_ids.dtype != torch.long:

            raise ValueError(
                "Token IDs must be torch.long"
            )

        if input_ids.device != self.device:

            raise ValueError(
                "Incorrect input device"
            )

    @torch.inference_mode()
    def _execute(
        self,
        state,
        input_ids,
        is_prefill
    ):

        self.cache.validate_state(state)

        self.validate_input(input_ids)

        num_tokens = input_ids.shape[1]

        start = state.length

        end = start + num_tokens

        previous_num_blocks = state.num_blocks

        # Allocate every required block before
        # launching transformer computation.
        self.cache.reserve(
            state,
            num_tokens
        )

        try:

            positions = torch.arange(
                start,
                end,
                device=self.device,
                dtype=torch.long
            )

            write_slots = self.cache.slot_mapping(
                state,
                start,
                num_tokens
            )

            read_slots = (

                None

                if is_prefill

                else self.cache.slot_mapping(
                    state,
                    0,
                    end
                )
            )

            logits = self.model.forward_paged(

                input_ids,

                cache=self.cache,

                positions=positions,

                write_slots=write_slots,

                read_slots=read_slots,

                is_prefill=is_prefill,

                last_token_only=True
            )

        except Exception:

            # Conservative rollback for ordinary
            # synchronous Python execution errors.
            # Do not reuse memory until queued
            # CUDA operations are complete.
            torch.cuda.synchronize(
                self.device
            )

            added = state.block_table[
                previous_num_blocks:
            ]

            for block_id in added:

                self.cache.allocator.release(
                    block_id
                )

            del state.block_table[
                previous_num_blocks:
            ]

            raise

        self.cache.commit(
            state,
            num_tokens
        )

        return logits

    def prefill(self, state, input_ids):

        if state.length != 0:

            raise RuntimeError(
                "Initial prefill requires an empty sequence"
            )

        return self._execute(
            state,
            input_ids,
            is_prefill=True
        )

    def decode(self, state, input_ids):

        self.validate_input(input_ids)

        if input_ids.shape[1] != 1:

            raise ValueError(
                "Decode requires one token"
            )

        if state.length == 0:

            raise RuntimeError(
                "Prefill must run first"
            )

        return self._execute(
            state,
            input_ids,
            is_prefill=False
        )

    def release_request(self, state):

        # Conservative synchronization for now.
        # Ensures queued reads/writes are complete.
        torch.cuda.synchronize(self.device)

        self.cache.release_request(state)
