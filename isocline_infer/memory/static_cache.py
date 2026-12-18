
import torch

from isocline_infer.config import ModelConfig


class StaticKVCache:

    def __init__(
        self,
        config: ModelConfig,
        batch_size=1,
        capacity=4096,
        device="cuda",
        dtype=torch.float16
    ):

        if batch_size <= 0:
            raise ValueError("Invalid batch size")

        if not 0 < capacity <= config.max_position_embeddings:
            raise ValueError("Invalid cache capacity")

        self.config = config
        self.batch_size = batch_size
        self.capacity = capacity
        self.device = torch.device(device)
        self.dtype = dtype

        shape = (
            config.num_hidden_layers,
            batch_size,
            config.num_key_value_heads,
            capacity,
            config.head_dim
        )

        # Initialize to zero because attention
        # will access fixed-capacity buffers.
        self.keys = torch.zeros(
            shape,
            device=device,
            dtype=dtype
        )

        self.values = torch.zeros_like(
            self.keys
        )

        # GPU-resident next write position.
        self.position = torch.zeros(
            1,
            device=device,
            dtype=torch.long
        )

        # Fixed GPU indices for attention masking.
        self.positions = torch.arange(
            capacity,
            device=device,
            dtype=torch.long
        )

        # Host-side bookkeeping.
        # Never use this inside a captured graph.
        self.length = 0

    @property
    def seq_len(self):
        return self.length

    @property
    def remaining_capacity(self):

        return self.capacity - self.length

    @property
    def bytes_per_token(self):

        return (
            2
            * self.config.num_hidden_layers
            * self.batch_size
            * self.config.num_key_value_heads
            * self.config.head_dim
            * self.keys.element_size()
        )

    @property
    def memory_bytes(self):

        return (
            self.keys.numel()
            * self.keys.element_size()
            +
            self.values.numel()
            * self.values.element_size()
        )

    @property
    def memory_mib(self):

        return self.memory_bytes / 1024**2

    @property
    def used_memory_bytes(self):

        return self.length * self.bytes_per_token

    @property
    def utilization(self):

        return self.length / self.capacity

    def ensure_capacity(self, num_tokens):

        if num_tokens < 0:
            raise ValueError("Invalid token count")

        if num_tokens > self.remaining_capacity:

            raise RuntimeError(
                "KV cache capacity exceeded: "
                f"used={self.length}, "
                f"requested={num_tokens}, "
                f"capacity={self.capacity}"
            )

    def write(
        self,
        layer_idx,
        key,
        value,
        positions
    ):
        """
        positions: GPU LongTensor [T]
        key/value: [B, H_kv, T, D]

        No host synchronization.
        No historical KV copying.
        """

        self.keys[layer_idx].index_copy_(
            2,
            positions,
            key
        )

        self.values[layer_idx].index_copy_(
            2,
            positions,
            value
        )

    def get_layer(self, layer_idx):

        return (
            self.keys[layer_idx],
            self.values[layer_idx]
        )

    def advance_gpu(self, num_tokens):

        self.position.add_(num_tokens)

    def advance_host(self, num_tokens):

        self.length += num_tokens

    def reset(self):

        # Preserve all existing allocations.
        self.keys.zero_()
        self.values.zero_()
        self.position.zero_()

        self.length = 0
