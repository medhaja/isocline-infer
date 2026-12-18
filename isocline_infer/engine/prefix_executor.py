import torch

from isocline_infer.engine.paged_executor import PagedModelExecutor
from isocline_infer.memory.prefix_cache import PrefixCache


class PrefixModelExecutor(PagedModelExecutor):

    def __init__(
        self,
        model,
        num_blocks=1024,
        block_size=16,
        namespace="isocline-infer-qwen-fp16-v1"
    ):

        super().__init__(
            model,
            num_blocks=num_blocks,
            block_size=block_size
        )

        self.prefix = PrefixCache(
            self.cache,
            namespace=namespace
        )

        self.last_hit_tokens = 0
        self.cow_count = 0

    def _prepare_append(self, state, count):

        target = state.length + count

        if target > self.model.config.max_position_embeddings:

            raise ValueError("Model context limit exceeded")

        required = state.required_blocks(target)

        additional = max(
            0,
            required - state.num_blocks
        )

        needs_cow = self.prefix.needs_copy_on_write(state)

        # Preflight both requirements before mutating
        # the request's block table.
        self.prefix.ensure_free(
            additional + int(needs_cow)
        )

        if needs_cow:

            self.prefix.copy_on_write(state)

            self.cow_count += 1

    @torch.inference_mode()
    def prefill(
        self,
        state,
        input_ids,
        use_prefix=True
    ):

        self.validate_input(input_ids)

        self.cache.validate_state(state)

        if state.length or state.block_table:

            raise RuntimeError("Request must be empty")

        if input_ids.shape[1] > (
            self.model.config.max_position_embeddings
        ):

            raise ValueError("Prompt exceeds context limit")

        token_ids = input_ids[0].tolist()

        try:

            hit_tokens = (

                self.prefix.attach(state, token_ids)

                if use_prefix else 0
            )

            self.last_hit_tokens = hit_tokens

            suffix = input_ids[:, hit_tokens:]

            self._prepare_append(
                state,
                suffix.shape[1]
            )

            logits = self._execute(

                state,

                suffix,

                is_prefill=(hit_tokens == 0)
            )

            if use_prefix:

                self.prefix.publish(
                    state,
                    token_ids
                )

            return logits

        except Exception:

            # Failed prefill is terminal for this request.
            if not state.closed:

                self.release_request(state)

            raise

    @torch.inference_mode()
    def decode(self, state, input_ids):

        self.cache.validate_state(state)

        self.validate_input(input_ids)

        if input_ids.shape[1] != 1:

            raise ValueError("Decode requires one token")

        if state.length == 0:

            raise RuntimeError("Prefill must run first")

        self._prepare_append(state, 1)

        return super().decode(
            state,
            input_ids
        )

    def fork_request(self, source, request_id):

        return self.prefix.fork(
            source,
            request_id
        )

    def clear_prefix_cache(self):

        torch.cuda.synchronize(self.device)

        self.prefix.clear()
    
    def memory_stats(self):

        cache = self.cache

        valid_slots = {}

        total_logical_tokens = 0
        request_block_references = 0

        for state in cache.requests.values():

            total_logical_tokens += state.length

            request_block_references += len(
                state.block_table
            )

            for i, block_id in enumerate(
                state.block_table
            ):

                valid = max(
                    0,
                    min(
                        cache.block_size,
                        state.length - i * cache.block_size
                    )
                )

                valid_slots[block_id] = max(
                    valid_slots.get(block_id, 0),
                    valid
                )

        # Cached complete blocks remain valid even
        # when no active request references them.
        for entry in self.prefix.entries.values():

            valid_slots[entry.block_id] = cache.block_size

        physical_tokens = sum(valid_slots.values())

        assigned_slots = (
            cache.allocator.num_used * cache.block_size
        )

        return {

            "active_requests": len(cache.requests),

            "logical_tokens": total_logical_tokens,

            "physical_valid_tokens": physical_tokens,

            "request_block_references": (
                request_block_references
            ),

            "used_physical_blocks": (
                cache.allocator.num_used
            ),

            "free_blocks": cache.allocator.num_free,

            "assigned_slots": assigned_slots,

            "unused_assigned_slots": (
                assigned_slots - physical_tokens
            ),

            "physical_utilization": (
                physical_tokens /
                (cache.num_blocks * cache.block_size)
            ),

            "assigned_memory_mib": (
                assigned_slots * cache.bytes_per_token /
                1024**2
            ),

            "pool_memory_mib": cache.memory_mib,

            "copy_on_write_count": self.cow_count
        }