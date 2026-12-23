from collections import OrderedDict
from dataclasses import dataclass

from isocline_infer.memory.prefix_hash import PrefixHasher
from isocline_infer.memory.block_allocator import OutOfBlocksError


@dataclass
class PrefixEntry:
    block_id: int
    block_hash: bytes


class PrefixCache:

    def __init__(
        self,
        cache,
        namespace="isocline-infer-qwen-fp16-v1"
    ):

        self.cache = cache
        self.allocator = cache.allocator
        self.block_size = cache.block_size

        self.hasher = PrefixHasher(
            self.block_size,
            namespace
        )

        self.entries = OrderedDict()

        self.lookups = 0
        self.hit_requests = 0
        self.eligible_tokens = 0
        self.reused_tokens = 0
        self.prompt_tokens = 0
        self.evictions = 0
        self.publications = 0

    def attach(self, state, token_ids):

        self.cache.validate_state(state)

        if state.length or state.block_table:
            raise RuntimeError("Expected empty request")

        # Leave at least one token for computing
        # the final prompt logits.
        hashes = self.hasher.hash_prefix(
            token_ids[:-1]
        )

        self.lookups += 1
        self.prompt_tokens += len(token_ids)
        self.eligible_tokens += (
            len(hashes) * self.block_size
        )

        matched = []

        for block_hash in hashes:

            entry = self.entries.get(block_hash)

            if entry is None:
                break

            self.allocator.retain(entry.block_id)

            matched.append(entry.block_id)

            self.entries.move_to_end(block_hash)

        state.block_table.extend(matched)

        state.block_hashes = hashes[:len(matched)]

        state.length = (
            len(matched) * self.block_size
        )

        self.reused_tokens += state.length

        if matched:
            self.hit_requests += 1

        return state.length

    def needs_publish(self, state):
        """True once a block was completed since the last publication."""

        return (
            state.length // self.block_size
            > len(state.block_hashes)
        )

    def publish(self, state, token_ids):

        self.cache.validate_state(state)

        if len(token_ids) != state.length:
            raise ValueError("Token history mismatch")

        hashes = self.hasher.hash_prefix(
            token_ids,
            known=state.block_hashes
        )

        state.block_hashes = hashes

        for logical_idx, block_hash in enumerate(hashes):

            if block_hash in self.entries:

                self.entries.move_to_end(block_hash)

                continue

            block_id = state.block_table[logical_idx]

            # The cache becomes an additional owner.
            self.allocator.retain(block_id)

            self.entries[block_hash] = PrefixEntry(
                block_id=block_id,
                block_hash=block_hash
            )

            self.publications += 1

    def evict_one(self):

        for key, entry in self.entries.items():

            # A count of one means that only the
            # prefix cache owns this block.
            if self.allocator.ref_count(
                entry.block_id
            ) == 1:

                del self.entries[key]

                self.allocator.release(entry.block_id)

                self.evictions += 1

                return True

        return False

    def ensure_free(self, required):

        if required < 0:
            raise ValueError("Invalid block requirement")

        # No eviction is necessary when the free pool can satisfy the
        # whole reservation. In steady-state decode this is called per
        # scheduled request, often with required == 0.
        if required <= self.allocator.num_free:
            return

        evictable = sum(
            self.allocator.ref_count(e.block_id) == 1
            for e in self.entries.values()
        )

        if required > self.allocator.num_free + evictable:

            raise OutOfBlocksError(
                "Insufficient free or evictable KV blocks"
            )

        while self.allocator.num_free < required:

            if not self.evict_one():

                raise OutOfBlocksError(
                    "Unable to reclaim KV blocks"
                )

    def clear(self):

        # Drop cache ownership, not request ownership.
        for entry in self.entries.values():

            self.allocator.release(entry.block_id)

        self.entries.clear()

    def stats(self):

        return {

            "lookups": self.lookups,

            "hit_requests": self.hit_requests,

            "request_hit_rate": (
                self.hit_requests / max(1, self.lookups)
            ),

            "eligible_token_hit_rate": (
                self.reused_tokens /
                max(1, self.eligible_tokens)
            ),

            "prompt_token_reuse_rate": (
                self.reused_tokens /
                max(1, self.prompt_tokens)
            ),

            "reused_tokens": self.reused_tokens,

            "cached_blocks": len(self.entries),

            "evictable_blocks": sum(
                self.allocator.ref_count(e.block_id) == 1
                for e in self.entries.values()
            ),

            "evictions": self.evictions,

            "publications": self.publications
        }
    def fork(self, source, request_id):

        self.cache.validate_state(source)

        child = self.cache.create_request(request_id)

        for block_id in source.block_table:

            self.allocator.retain(block_id)

            child.block_table.append(block_id)

        child.length = source.length

        return child

    def needs_copy_on_write(self, state):

        offset = state.length % self.block_size

        if offset == 0:
            return False

        block_id = state.block_table[
            state.length // self.block_size
        ]

        return self.allocator.ref_count(block_id) > 1

    def copy_on_write(self, state):

        self.cache.validate_state(state)

        if not self.needs_copy_on_write(state):
            return False

        logical_idx = state.length // self.block_size

        valid = state.length % self.block_size

        old_block = state.block_table[logical_idx]

        self.ensure_free(1)

        new_block = self.allocator.allocate()[0]

        try:

            # ISOCLINE_INFER_INT8_KV_M3B: copy scales along with quantized K/V.
            if getattr(self.cache, "kv_format", None) in ("int8", "packed_kv"):
                self.cache.copy_valid_prefix(old_block, new_block, valid)
            else:
                # Copy valid K/V data for every layer.
                self.cache.keys[
                    :, new_block, :valid
                ].copy_(
                    self.cache.keys[:, old_block, :valid]
                )

                self.cache.values[
                    :, new_block, :valid
                ].copy_(
                    self.cache.values[:, old_block, :valid]
                )

        except Exception:

            import torch

            torch.cuda.synchronize(self.cache.device)

            self.allocator.release(new_block)

            raise

        state.block_table[logical_idx] = new_block

        self.allocator.release(old_block)

        return True