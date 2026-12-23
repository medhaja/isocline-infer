
import torch

from isocline_infer.memory.block_allocator import (
    BlockAllocator
)

from isocline_infer.memory.sequence import (
    SequenceState
)


class PagedKVCache:

    def __init__(
        self,
        config,
        num_blocks=1024,
        block_size=16,
        device="cuda",
        dtype=torch.float16
    ):

        if block_size <= 0:
            raise ValueError("Invalid block size")

        self.config = config
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.device = torch.device(device)
        self.dtype = dtype

        self.allocator = BlockAllocator(
            num_blocks
        )

        shape = (
            config.num_hidden_layers,
            num_blocks,
            block_size,
            config.num_key_value_heads,
            config.head_dim
        )

        self.keys = torch.empty(
            shape,
            device=device,
            dtype=dtype
        )

        self.values = torch.empty_like(
            self.keys
        )

        self.requests = {}
        self.graph_scratch_slots = 0

    def reserve_graph_scratch(self, slots):
        """Extend physical storage before any request or graph uses it.

        Scratch blocks are deliberately invisible to the request allocator.
        """
        if slots <= 0 or self.graph_scratch_slots:
            raise ValueError("Invalid or repeated scratch reservation")
        if self.requests or self.allocator.num_used:
            raise RuntimeError("Scratch must be reserved before cache use")
        blocks = (slots + self.block_size - 1) // self.block_size
        shape = list(self.keys.shape)
        shape[1] = self.num_blocks + blocks
        # Nothing is stored yet, so free the old pool first instead of briefly
        # holding both. That doubled the memory needed at startup.
        self.keys = self.values = None
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        self.keys = torch.empty(shape, device=self.device, dtype=self.dtype)
        self.values = torch.empty_like(self.keys)
        self.graph_scratch_slots = blocks * self.block_size
        return torch.arange(
            self.num_blocks * self.block_size,
            self.num_blocks * self.block_size + slots,
            device=self.device, dtype=torch.long
        )

    @property
    def bytes_per_token(self):

        return (
            2
            * self.config.num_hidden_layers
            * self.config.num_key_value_heads
            * self.config.head_dim
            * self.keys.element_size()
        )

    @property
    def bytes_per_block(self):

        return (
            self.block_size
            * self.bytes_per_token
        )

    @property
    def memory_bytes(self):

        return (
            self.num_blocks
            * self.bytes_per_block
        )

    @property
    def memory_mib(self):

        return self.memory_bytes / 1024**2

    def create_request(self, request_id):

        if request_id in self.requests:

            raise ValueError(
                "Request ID already exists"
            )

        state = SequenceState(
            request_id=request_id,
            block_size=self.block_size
        )

        self.requests[request_id] = state

        return state

    def validate_state(self, state):

        if (
            state.closed
            or self.requests.get(
                state.request_id
            ) is not state
        ):

            raise RuntimeError(
                "Inactive or unknown request"
            )

    def reserve(self, state, num_tokens):

        self.validate_state(state)

        if num_tokens <= 0:

            raise ValueError(
                "Reservation must be positive"
            )

        target_length = (
            state.length + num_tokens
        )

        if (
            target_length
            > self.config.max_position_embeddings
        ):

            raise ValueError(
                "Model context limit exceeded"
            )

        required = state.required_blocks(
            target_length
        )

        additional = max(
            0,
            required - state.num_blocks
        )

        if additional:

            blocks = self.allocator.allocate(
                additional
            )

            state.block_table.extend(blocks)

    def slot_mapping(
        self,
        state,
        start,
        count
    ):

        self.validate_state(state)

        if (
            start < 0
            or count <= 0
            or start + count
            > state.allocated_slots
        ):

            raise ValueError(
                "Invalid slot mapping range"
            )

        slots = [

            state.physical_slot(pos)

            for pos in range(
                start,
                start + count
            )
        ]

        return torch.tensor(
            slots,
            device=self.device,
            dtype=torch.long
        )

    def write(
        self,
        layer_idx,
        slots,
        key,
        value
    ):
        """
        key/value: [1, H_kv, T, D]
        slots:     [T]
        """

        expected = (
            1,
            self.config.num_key_value_heads,
            slots.numel(),
            self.config.head_dim
        )

        if key.shape != expected:

            raise ValueError(
                "Invalid key shape"
            )

        if value.shape != expected:

            raise ValueError(
                "Invalid value shape"
            )

        # Flatten physical blocks and offsets
        # into a single physical-slot dimension.
        flat_keys = self.keys[layer_idx].view(
            -1,
            self.config.num_key_value_heads,
            self.config.head_dim
        )

        flat_values = self.values[layer_idx].view(
            -1,
            self.config.num_key_value_heads,
            self.config.head_dim
        )

        # [1, H, T, D] -> [T, H, D]
        key = key[0].transpose(0, 1)

        value = value[0].transpose(0, 1)

        flat_keys.index_copy_(
            0,
            slots,
            key
        )

        flat_values.index_copy_(
            0,
            slots,
            value
        )

    def gather(
        self,
        layer_idx,
        slots
    ):
        """
        Reference implementation.

        Read physical slots in logical order.

        Returns [1, H_kv, T, D].
        """

        flat_keys = self.keys[layer_idx].view(
            -1,
            self.config.num_key_value_heads,
            self.config.head_dim
        )

        flat_values = self.values[layer_idx].view(
            -1,
            self.config.num_key_value_heads,
            self.config.head_dim
        )

        key = flat_keys.index_select(
            0,
            slots
        )

        value = flat_values.index_select(
            0,
            slots
        )

        key = key.transpose(
            0, 1
        ).unsqueeze(0)

        value = value.transpose(
            0, 1
        ).unsqueeze(0)

        return key, value

    def commit(self, state, num_tokens):

        self.validate_state(state)

        if (
            num_tokens <= 0
            or state.length + num_tokens
            > state.allocated_slots
        ):

            raise RuntimeError(
                "Invalid commit"
            )

        state.length += num_tokens

    def release_request(self, state):

        self.validate_state(state)

        for block_id in state.block_table:

            self.allocator.release(block_id)

        state.block_table.clear()

        state.closed = True

        del self.requests[state.request_id]

    def stats(self):

        used_tokens = sum(
            state.length
            for state in self.requests.values()
        )

        assigned_slots = (
            self.allocator.num_used
            * self.block_size
        )

        total_slots = (
            self.num_blocks
            * self.block_size
        )

        return {

            "active_requests": len(self.requests),

            "total_blocks": self.num_blocks,

            "free_blocks": self.allocator.num_free,

            "used_blocks": self.allocator.num_used,

            "used_tokens": used_tokens,

            "assigned_slots": assigned_slots,

            "unused_assigned_slots": (
                assigned_slots - used_tokens
            ),

            "total_slots": total_slots,

            "pool_memory_mib": self.memory_mib,

            "assigned_memory_mib": (
                assigned_slots
                * self.bytes_per_token
                / 1024**2
            ),

            "tail_waste_mib": (
                (assigned_slots - used_tokens)
                * self.bytes_per_token
                / 1024**2
            ),

            "pool_utilization": (
                used_tokens / total_slots
            )
        }
