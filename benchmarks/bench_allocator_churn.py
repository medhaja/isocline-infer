
import random
import time

from isocline_infer.memory.block_allocator import (
    BlockAllocator
)


def main():

    rng = random.Random(42)

    allocator = BlockAllocator(
        num_blocks=1024
    )

    active = {}

    next_request_id = 0

    events = 100000

    allocated = 0

    released = 0

    rejected = 0

    peak_blocks = 0

    start = time.perf_counter()

    for _ in range(events):

        if not active or rng.random() < 0.55:

            count = rng.randint(1, 32)

            if count <= allocator.num_free:

                blocks = allocator.allocate(
                    count
                )

                active[next_request_id] = blocks

                next_request_id += 1

                allocated += len(blocks)

            else:

                rejected += 1

        else:

            request_id = rng.choice(
                list(active)
            )

            blocks = active.pop(
                request_id
            )

            for block in blocks:

                allocator.release(block)

            released += len(blocks)

        peak_blocks = max(

            peak_blocks,

            allocator.num_used
        )

    elapsed = time.perf_counter() - start

    for blocks in active.values():

        for block in blocks:

            allocator.release(block)

        released += len(blocks)

    allocator.check_invariants()

    print("Events:", events)

    print(
        "Event throughput:",
        events / elapsed,
        "events/sec"
    )

    print("Allocated blocks:", allocated)

    print("Released blocks:", released)

    print("Rejected admissions:", rejected)

    print("Peak used blocks:", peak_blocks)

    print("Final free blocks:", allocator.num_free)

    assert allocated == released

    assert allocator.num_free == 1024


if __name__ == "__main__":
    main()
