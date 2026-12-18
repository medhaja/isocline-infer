import random
import time

import torch

from isocline_infer.config import ModelConfig
from isocline_infer.memory.paged_cache import PagedKVCache
from isocline_infer.memory.prefix_cache import PrefixCache


def main():

    rng = random.Random(42)

    config = ModelConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=512
    )

    pool = PagedKVCache(
        config,
        num_blocks=128,
        block_size=4,
        device="cpu",
        dtype=torch.float32
    )

    prefix = PrefixCache(pool)

    templates = [
        [i] * 16
        for i in range(64)
    ]

    events = 10000

    start = time.perf_counter()

    for i in range(events):

        # Most traffic targets a small hot set.
        template_id = (

            rng.randrange(8)

            if rng.random() < 0.8

            else rng.randrange(64)
        )

        tokens = templates[template_id] + [99]

        state = pool.create_request(str(i))

        reused = prefix.attach(state, tokens)

        new_tokens = len(tokens) - reused

        required = state.required_blocks(
            len(tokens)
        )

        additional = required - state.num_blocks

        prefix.ensure_free(additional)

        pool.reserve(state, new_tokens)

        # Populate valid synthetic KV positions.
        slots = pool.slot_mapping(
            state,
            reused,
            new_tokens
        )

        for layer in range(config.num_hidden_layers):

            kv = torch.zeros(
                1,
                config.num_key_value_heads,
                new_tokens,
                config.head_dim
            )

            pool.write(
                layer, slots, kv, kv
            )

        pool.commit(state, new_tokens)

        prefix.publish(state, tokens)

        pool.release_request(state)

        if i % 100 == 0:

            pool.allocator.check_invariants()

    elapsed = time.perf_counter() - start

    print("Requests:", events)

    print(
        "Simulation throughput:",
        events / elapsed,
        "requests/sec"
    )

    print(prefix.stats())

    print(
        "Free blocks before clear:",
        pool.allocator.num_free
    )

    prefix.clear()

    pool.allocator.check_invariants()

    print(
        "Free blocks after clear:",
        pool.allocator.num_free
    )

    assert pool.allocator.num_free == 128


if __name__ == "__main__":
    main()