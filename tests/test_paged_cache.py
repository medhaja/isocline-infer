
import pytest
import torch

from isocline_infer.config import ModelConfig

from isocline_infer.memory.paged_cache import (
    PagedKVCache
)

from isocline_infer.memory.block_allocator import (
    OutOfBlocksError
)


@pytest.fixture
def cache():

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

        device="cuda",

        dtype=torch.float32
    )


def test_pool_shape(cache):

    assert cache.keys.shape == (
        2, 8, 4, 2, 16
    )

    assert cache.values.shape == cache.keys.shape


def test_block_boundary(cache):

    state = cache.create_request("A")

    cache.reserve(state, 4)
    cache.commit(state, 4)

    assert state.num_blocks == 1

    cache.reserve(state, 1)
    cache.commit(state, 1)

    assert state.num_blocks == 2
    assert state.unused_slots == 3


def test_noncontiguous_mapping(cache):

    a = cache.create_request("A")
    b = cache.create_request("B")

    cache.reserve(a, 4)
    cache.commit(a, 4)

    cache.reserve(b, 4)
    cache.commit(b, 4)

    cache.reserve(a, 2)

    assert a.block_table == [0, 2]

    slots = cache.slot_mapping(
        a, 0, 6
    )

    assert slots.tolist() == [
        0, 1, 2, 3, 8, 9
    ]


def test_write_and_gather(cache):

    a = cache.create_request("A")
    b = cache.create_request("B")

    cache.reserve(a, 4)
    cache.commit(a, 4)

    cache.reserve(b, 4)
    cache.commit(b, 4)

    cache.reserve(a, 2)

    slots = cache.slot_mapping(
        a, 0, 6
    )

    key = torch.randn(
        1, 2, 6, 16,
        device="cuda"
    )

    value = torch.randn_like(key)

    cache.write(
        0, slots, key, value
    )

    actual_key, actual_value = (
        cache.gather(0, slots)
    )

    torch.testing.assert_close(
        actual_key, key,
        atol=0, rtol=0
    )

    torch.testing.assert_close(
        actual_value, value,
        atol=0, rtol=0
    )


def test_request_isolation(cache):

    a = cache.create_request("A")
    b = cache.create_request("B")

    cache.reserve(a, 3)
    cache.reserve(b, 3)

    slots_a = cache.slot_mapping(a, 0, 3)

    slots_b = cache.slot_mapping(b, 0, 3)

    key_a = torch.ones(
        1, 2, 3, 16,
        device="cuda"
    )

    key_b = torch.full_like(key_a, 99)

    cache.write(
        0, slots_a, key_a, key_a
    )

    cache.write(
        0, slots_b, key_b, key_b
    )

    actual_a, _ = cache.gather(
        0, slots_a
    )

    torch.testing.assert_close(
        actual_a, key_a
    )


def test_release_all_blocks(cache):

    state = cache.create_request("A")

    cache.reserve(state, 9)
    cache.commit(state, 9)

    assert cache.allocator.num_used == 3

    cache.release_request(state)

    assert cache.allocator.num_free == 8

    assert len(cache.requests) == 0

    assert state.closed


def test_pool_exhaustion(cache):

    state = cache.create_request("A")

    cache.reserve(state, 32)
    cache.commit(state, 32)

    b = cache.create_request("B")

    with pytest.raises(OutOfBlocksError):

        cache.reserve(b, 1)

    assert b.block_table == []
    assert b.length == 0

    cache.release_request(state)

    cache.reserve(b, 1)

    assert b.num_blocks == 1


def test_memory_accounting(cache):

    state = cache.create_request("A")

    cache.reserve(state, 5)
    cache.commit(state, 5)

    stats = cache.stats()

    assert stats["used_blocks"] == 2

    assert stats["assigned_slots"] == 8

    assert stats["used_tokens"] == 5

    assert stats["unused_assigned_slots"] == 3

    assert cache.bytes_per_token == 512

    assert cache.memory_bytes == 16384


def test_closed_request_rejected(cache):

    state = cache.create_request("A")

    cache.release_request(state)

    with pytest.raises(RuntimeError):

        cache.reserve(state, 1)
