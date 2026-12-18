
import random

import pytest

from isocline_infer.memory.block_allocator import (
    BlockAllocator,
    OutOfBlocksError
)


def test_initial_state():

    allocator = BlockAllocator(8)

    assert allocator.num_free == 8
    assert allocator.num_used == 0

    allocator.check_invariants()


def test_allocate():

    allocator = BlockAllocator(8)

    blocks = allocator.allocate(3)

    assert len(blocks) == 3
    assert len(set(blocks)) == 3
    assert allocator.num_free == 5

    allocator.check_invariants()


def test_release():

    allocator = BlockAllocator(4)

    block = allocator.allocate()[0]

    allocator.release(block)

    assert allocator.num_free == 4

    allocator.check_invariants()


def test_reuse():

    allocator = BlockAllocator(1)

    block = allocator.allocate()[0]

    allocator.release(block)

    assert allocator.allocate()[0] == block


def test_out_of_blocks_is_atomic():

    allocator = BlockAllocator(4)

    allocator.allocate(3)

    before = list(allocator.free_blocks)

    with pytest.raises(OutOfBlocksError):

        allocator.allocate(2)

    assert list(allocator.free_blocks) == before

    assert allocator.num_used == 3

    allocator.check_invariants()


def test_double_free():

    allocator = BlockAllocator(2)

    block = allocator.allocate()[0]

    allocator.release(block)

    with pytest.raises(RuntimeError):

        allocator.release(block)


def test_reference_counting():

    allocator = BlockAllocator(2)

    block = allocator.allocate()[0]

    allocator.retain(block)

    assert allocator.ref_count(block) == 2

    allocator.release(block)

    assert allocator.ref_count(block) == 1
    assert allocator.num_free == 1

    allocator.release(block)

    assert allocator.num_free == 2

    allocator.check_invariants()


def test_cannot_retain_free_block():

    allocator = BlockAllocator(2)

    with pytest.raises(RuntimeError):

        allocator.retain(0)


def test_randomized_allocation():

    rng = random.Random(42)

    allocator = BlockAllocator(64)

    active = []

    for _ in range(10000):

        if allocator.num_free and (
            not active or rng.random() < 0.5
        ):

            block = allocator.allocate()[0]

            assert block not in active

            active.append(block)

        elif active:

            block = active.pop(
                rng.randrange(len(active))
            )

            allocator.release(block)

        allocator.check_invariants()

    for block in active:

        allocator.release(block)

    assert allocator.num_free == 64
