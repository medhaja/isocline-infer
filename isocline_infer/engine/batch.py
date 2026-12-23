from dataclasses import dataclass

import torch

from isocline_infer.memory.sequence import SequenceState


@dataclass
class BatchItem:

    state: SequenceState

    token_ids: list[int]

    # Only the scheduler (or a controlled decode benchmark) supplies this.
    # A one-token prefill tail is not decode.
    is_decode: bool = False


@dataclass
class BatchSegment:

    request_id: str

    start: int

    end: int

    past_length: int

    read_slots: torch.Tensor

    @property
    def query_length(self):
        return self.end - self.start


@dataclass
class PackedBatch:

    input_ids: torch.Tensor

    positions: torch.Tensor

    write_slots: torch.Tensor

    last_indices: torch.Tensor

    segments: list[BatchSegment]

    packed_graph_metadata: torch.Tensor | None = None

    # Only produced by the uniform eager compact metadata builder.
    dense_decode_slots: torch.Tensor | None = None

    # Trusted physical block-table metadata, only on the opt-in eager path.
    block_decode_metadata: object | None = None

    # Trusted direct attention metadata for the leading decode rows in a
    # mixed eager batch. Never use as a whole-batch graph key.
    mixed_block_decode_metadata: object | None = None

    # Direct prefill suffix metadata; may cover a pure prefill batch.
    mixed_prefill_metadata: object | None = None

    # Temporary, forward-local shared RoPE; never retained across graph replay.
    prefill_rope: object | None = None

    @property
    def num_tokens(self):
        return self.input_ids.shape[1]