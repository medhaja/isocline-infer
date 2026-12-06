import torch

from nanoserve.engine.batch import (
    BatchItem,
    BatchSegment,
    PackedBatch
)

from nanoserve.engine.prefix_executor import (
    PrefixModelExecutor
)


class BatchedModelExecutor(PrefixModelExecutor):

    def __init__(self, *args, **kwargs):

        super().__init__(*args, **kwargs)

        self.forward_calls = 0

        self.computed_tokens = 0

        self.max_batch_tokens = 0

        self.max_batch_requests = 0

        self.failed = False

    def additional_blocks(self, state, count):

        self.cache.validate_state(state)

        target = state.length + count

        if target > self.model.config.max_position_embeddings:
            raise ValueError("Context limit exceeded")

        required = state.required_blocks(target)

        additional = max(
            0,
            required - state.num_blocks
        )

        return (
            additional
            + int(self.prefix.needs_copy_on_write(state))
        )

    def build_batch(self, items):

        token_ids = []

        positions = []

        write_slots = []

        last_indices = []

        segments = []

        for item in items:

            state = item.state

            count = len(item.token_ids)

            past_length = state.length

            end_length = past_length + count

            start = len(token_ids)

            end = start + count

            token_ids.extend(item.token_ids)

            positions.extend(
                range(past_length, end_length)
            )

            write_slots.extend(
                state.physical_slot(pos)
                for pos in range(
                    past_length,
                    end_length
                )
            )

            read_slots = self.cache.slot_mapping(
                state,
                0,
                end_length
            )

            last_indices.append(end - 1)

            segments.append(
                BatchSegment(
                    request_id=state.request_id,
                    start=start,
                    end=end,
                    past_length=past_length,
                    read_slots=read_slots
                )
            )

        def tensor(values):

            return torch.tensor(
                values,
                device=self.device,
                dtype=torch.long
            )

        return PackedBatch(

            input_ids=tensor(token_ids).unsqueeze(0),

            positions=tensor(positions),

            write_slots=tensor(write_slots),

            last_indices=tensor(last_indices),

            segments=segments
        )

    @torch.inference_mode()
    def execute_batch(self, items):

        if self.failed:
            raise RuntimeError("Executor is invalidated")

        items = list(items)

        if not items:
            raise ValueError("Empty batch")

        seen = set()

        required = 0

        for item in items:

            self.cache.validate_state(item.state)

            request_id = item.state.request_id

            if request_id in seen:
                raise ValueError("Duplicate request")

            seen.add(request_id)

            if not item.token_ids:
                raise ValueError("Empty batch segment")

            if any(
                t < 0 or t >= self.model.config.vocab_size
                for t in item.token_ids
            ):
                raise ValueError("Invalid token ID")

            required += self.additional_blocks(
                item.state,
                len(item.token_ids)
            )

        # Preflight the complete batch before allocation.
        self.prefix.ensure_free(required)

        original_sizes = {
            item.state.request_id: item.state.num_blocks
            for item in items
        }

        try:

            for item in items:

                self._prepare_append(
                    item.state,
                    len(item.token_ids)
                )

                self.cache.reserve(
                    item.state,
                    len(item.token_ids)
                )

            batch = self.build_batch(items)

            logits = self.model.forward_batch(
                batch,
                self.cache
            )

            # Correctness-first synchronization.
            torch.cuda.synchronize(self.device)

        except Exception:

            # Do not reclaim blocks if GPU execution
            # itself is in an unrecoverable error state.
            try:
                torch.cuda.synchronize(self.device)
            except Exception:
                self.failed = True
                raise

            for item in items:

                state = item.state

                old_size = original_sizes[
                    state.request_id
                ]

                added = state.block_table[old_size:]

                for block_id in added:

                    self.cache.allocator.release(
                        block_id
                    )

                del state.block_table[old_size:]

            raise

        for item in items:

            self.cache.commit(
                item.state,
                len(item.token_ids)
            )

        self.forward_calls += 1

        self.computed_tokens += batch.num_tokens

        self.max_batch_tokens = max(
            self.max_batch_tokens,
            batch.num_tokens
        )

        self.max_batch_requests = max(
            self.max_batch_requests,
            len(items)
        )

        return logits