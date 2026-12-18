import pytest
import torch

from isocline_infer.config import ModelConfig
from isocline_infer.memory.paged_cache import PagedKVCache
from isocline_infer.memory.prefix_cache import PrefixCache
from isocline_infer.memory.block_allocator import OutOfBlocksError


@pytest.fixture
def pool():

    config = ModelConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=512
    )

    return PagedKVCache(
        config,
        num_blocks=8,
        block_size=4,
        device="cpu",
        dtype=torch.float32
    )


def publish(pool, prefix, name, tokens):

    state = pool.create_request(name)

    pool.reserve(state, len(tokens))

    # Initialize test KV storage before publication.
    for block in state.block_table:

        pool.keys[:, block].zero_()
        pool.values[:, block].zero_()

    pool.commit(state, len(tokens))

    prefix.publish(state, tokens)

    return state


def test_cold_miss(pool):

    prefix = PrefixCache(pool)

    state = pool.create_request("A")

    assert prefix.attach(state, [1, 2, 3, 4, 5]) == 0


def test_warm_hit_after_release(pool):

    prefix = PrefixCache(pool)

    tokens = [1, 2, 3, 4, 5]

    a = publish(pool, prefix, "A", tokens)

    block = a.block_table[0]

    pool.release_request(a)

    assert pool.allocator.ref_count(block) == 1

    b = pool.create_request("B")

    assert prefix.attach(b, tokens) == 4

    assert b.block_table == [block]

    assert pool.allocator.ref_count(block) == 2


def test_longest_prefix(pool):

    prefix = PrefixCache(pool)

    a = publish(
        pool, prefix, "A",
        [1, 2, 3, 4, 5, 6, 7, 8, 9]
    )

    b = pool.create_request("B")

    hits = prefix.attach(
        b,
        [1, 2, 3, 4, 9, 9, 9, 9, 10]
    )

    assert hits == 4

    assert b.block_table[0] == a.block_table[0]


def test_partial_blocks_not_published(pool):

    prefix = PrefixCache(pool)

    publish(
        pool, prefix, "A",
        [1, 2, 3, 4, 5, 6]
    )

    assert len(prefix.entries) == 1


def test_pinned_block_not_evicted(pool):

    prefix = PrefixCache(pool)

    publish(
        pool, prefix, "A",
        [1, 2, 3, 4]
    )

    assert prefix.evict_one() is False


def test_lru_eviction(pool):

    prefix = PrefixCache(pool)

    a = publish(
        pool, prefix, "A",
        [1, 2, 3, 4]
    )

    b = publish(
        pool, prefix, "B",
        [5, 6, 7, 8]
    )

    block_a = a.block_table[0]
    block_b = b.block_table[0]

    pool.release_request(a)
    pool.release_request(b)

    # Access A again, making B the LRU entry.
    c = pool.create_request("C")

    prefix.attach(c, [1, 2, 3, 4, 9])

    pool.release_request(c)

    assert prefix.evict_one()

    assert pool.allocator.ref_count(block_b) == 0

    assert pool.allocator.ref_count(block_a) == 1


def test_clear_preserves_active_request(pool):

    prefix = PrefixCache(pool)

    a = publish(
        pool, prefix, "A",
        [1, 2, 3, 4]
    )

    block = a.block_table[0]

    prefix.clear()

    assert pool.allocator.ref_count(block) == 1

    pool.release_request(a)

    assert pool.allocator.num_free == 8


def test_insufficient_capacity(pool):

    prefix = PrefixCache(pool)

    publish(
        pool, prefix, "A",
        list(range(32))
    )

    with pytest.raises(OutOfBlocksError):
        prefix.ensure_free(1)

    assert pool.allocator.num_free == 0


def test_reclaim_cached_blocks(pool):

    prefix = PrefixCache(pool)

    a = publish(
        pool, prefix, "A",
        list(range(32))
    )

    pool.release_request(a)

    assert pool.allocator.num_free == 0

    prefix.ensure_free(3)

    assert pool.allocator.num_free == 3

    assert prefix.evictions == 3

    pool.allocator.check_invariants()


def test_exact_boundary_recomputes_tail(pool):

    prefix = PrefixCache(pool)

    tokens = list(range(8))

    publish(pool, prefix, "A", tokens)

    b = pool.create_request("B")

    assert prefix.attach(b, tokens) == 4


def test_duplicate_publication(pool):

    prefix = PrefixCache(pool)

    tokens = [1, 2, 3, 4]

    a = publish(pool, prefix, "A", tokens)

    block = a.block_table[0]

    count = pool.allocator.ref_count(block)

    prefix.publish(a, tokens)

    assert pool.allocator.ref_count(block) == count