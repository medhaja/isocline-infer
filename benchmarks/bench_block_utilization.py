
import math
import random

from isocline_infer.memory.block_allocator import (
    BlockAllocator
)


BYTES_PER_TOKEN = 12 * 1024

MIB = 1024**2

STATIC_CAPACITY = 4096


def benchmark(lengths, block_size):

    required_blocks = sum(

        math.ceil(length / block_size)

        for length in lengths
    )

    allocator = BlockAllocator(
        required_blocks + 128
    )

    assignments = []

    for length in lengths:

        count = math.ceil(
            length / block_size
        )

        assignments.append(
            allocator.allocate(count)
        )

    occupied = sum(lengths)

    assigned = (
        allocator.num_used * block_size
    )

    static_slots = (
        len(lengths) * STATIC_CAPACITY
    )

    print(
        f"\nRequests: {len(lengths)}"
    )

    print(
        f"Block size: {block_size}"
    )

    print(
        f"Occupied tokens: {occupied}"
    )

    print(
        f"Assigned slots: {assigned}"
    )

    print(
        f"Static MiB: "
        f"{static_slots * BYTES_PER_TOKEN / MIB:.3f}"
    )

    print(
        f"Paged assigned MiB: "
        f"{assigned * BYTES_PER_TOKEN / MIB:.3f}"
    )

    print(
        f"Tail waste MiB: "
        f"{(assigned - occupied) * BYTES_PER_TOKEN / MIB:.3f}"
    )

    print(
        f"Memory savings: "
        f"{100 * (1 - assigned/static_slots):.2f}%"
    )

    print(
        f"Assigned-slot utilization: "
        f"{100 * occupied / assigned:.2f}%"
    )

    for blocks in assignments:

        for block_id in blocks:

            allocator.release(block_id)

    allocator.check_invariants()

    assert allocator.num_used == 0


def main():

    rng = random.Random(42)

    for num_requests in [8, 16, 32, 64, 128]:

        lengths = [

            rng.randint(64, 2048)

            for _ in range(num_requests)
        ]

        # Identical workloads for all block sizes.
        for block_size in [8, 16, 32, 64]:

            benchmark(
                lengths,
                block_size
            )


if __name__ == "__main__":
    main()
