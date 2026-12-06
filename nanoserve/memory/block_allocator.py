
from collections import deque


class OutOfBlocksError(RuntimeError):
    pass


class BlockAllocator:

    def __init__(self, num_blocks):

        if num_blocks <= 0:
            raise ValueError("Invalid number of blocks")

        self.num_blocks = num_blocks

        self.free_blocks = deque(
            range(num_blocks)
        )

        self.ref_counts = [0] * num_blocks

    @property
    def num_free(self):
        return len(self.free_blocks)

    @property
    def num_used(self):
        return self.num_blocks - self.num_free

    @property
    def utilization(self):
        return self.num_used / self.num_blocks

    def _validate(self, block_id):

        if not 0 <= block_id < self.num_blocks:
            raise ValueError("Invalid block ID")

    def allocate(self, count=1):

        if count <= 0:
            raise ValueError("Invalid allocation count")

        # Check before modifying any state.
        # Allocation must be all-or-nothing.
        if count > self.num_free:

            raise OutOfBlocksError(
                f"Requested {count} blocks, "
                f"but only {self.num_free} available"
            )

        result = []

        for _ in range(count):

            block_id = self.free_blocks.popleft()

            assert self.ref_counts[block_id] == 0

            self.ref_counts[block_id] = 1

            result.append(block_id)

        return result

    def retain(self, block_id):

        self._validate(block_id)

        if self.ref_counts[block_id] == 0:

            raise RuntimeError(
                "Cannot retain a free block"
            )

        self.ref_counts[block_id] += 1

    def release(self, block_id):

        self._validate(block_id)

        if self.ref_counts[block_id] == 0:

            raise RuntimeError(
                "Double free detected"
            )

        self.ref_counts[block_id] -= 1

        if self.ref_counts[block_id] == 0:

            self.free_blocks.append(block_id)

    def ref_count(self, block_id):

        self._validate(block_id)

        return self.ref_counts[block_id]

    def check_invariants(self):

        free = set(self.free_blocks)

        assert len(free) == len(self.free_blocks)

        assert all(
            0 <= b < self.num_blocks
            for b in free
        )

        for block_id, count in enumerate(
            self.ref_counts
        ):

            assert count >= 0

            assert (
                (count == 0)
                == (block_id in free)
            )
