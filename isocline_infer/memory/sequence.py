
from dataclasses import dataclass, field


@dataclass
class SequenceState:

    request_id: str

    block_size: int

    block_table: list[int] = field(
        default_factory=list
    )

    length: int = 0

    closed: bool = False

    # Chained hashes of the completed blocks, in logical order. Token history
    # is append-only, so publication only hashes newly completed blocks.
    block_hashes: list[bytes] = field(
        default_factory=list
    )

    @property
    def num_blocks(self):

        return len(self.block_table)

    @property
    def allocated_slots(self):

        return self.num_blocks * self.block_size

    @property
    def unused_slots(self):

        return self.allocated_slots - self.length

    def required_blocks(self, total_tokens):

        if total_tokens < 0:
            raise ValueError("Invalid token count")

        return (
            total_tokens + self.block_size - 1
        ) // self.block_size

    def physical_slot(self, position):

        if self.closed:
            raise RuntimeError("Sequence is closed")

        if not 0 <= position < self.allocated_slots:

            raise IndexError(
                "Position outside allocated capacity"
            )

        logical_block = (
            position // self.block_size
        )

        offset = position % self.block_size

        physical_block = (
            self.block_table[logical_block]
        )

        return (
            physical_block * self.block_size
            + offset
        )
