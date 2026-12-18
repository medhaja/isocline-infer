"""Graph-compatible packed KV reference. No native INT4 kernel in this milestone.

The allocator owns slot validity and duplicate-free writes. Groups are per token,
head, and contiguous channels; K/V use independent FP32 symmetric scales.
Signed INT4 uses [-7, 7] with low nibble first; signed INT8 uses [-127, 127].
"""
from dataclasses import dataclass
import torch
from isocline_infer.memory.int8_kv_layout import Int8KVLayout
from isocline_infer.memory.block_allocator import BlockAllocator
from isocline_infer.memory.int8_paged_cache import Int8PagedKVCache

# mode: (K bits, V bits, G size)
FORMATS = {"int4_g16": (4, 4, 16), "int4_g8": (4, 4, 8),
           "k8v4_g16": (8, 4, 16), "k4v8_g16": (4, 8, 16)}


@dataclass(frozen=True)
class PackedKVLayout(Int8KVLayout):
    key_bits: int = 4
    value_bits: int = 4
    group_size: int = 16

    def __post_init__(self):
        super().__post_init__()
        if (self.head_dim != 64 or self.key_bits not in (4, 8)
                or self.value_bits not in (4, 8) or self.group_size not in (8, 16)):
            raise ValueError("Expected D=64, 4/8 bits and group 8/16")

    @property
    def groups(self):
        return self.head_dim // self.group_size

    def payload_width(self, bits):
        return self.head_dim * bits // 8

    @property
    def packed_bytes_per_token(self):
        return self.layers * self.kv_heads * (
            self.payload_width(self.key_bits) + self.payload_width(self.value_bits)
            + 8 * self.groups
        )

    @property
    def packed_bytes(self):
        return self.physical_slots * self.packed_bytes_per_token


def quantize(x, bits, group):
    if bits not in (4, 8) or group not in (8, 16) or x.dtype != torch.float16 or x.shape[-1] != 64:
        raise ValueError("Expected FP16 vectors, D=64")
    a = x.float().reshape(*x.shape[:-1], 64 // group, group)
    limit = 7 if bits == 4 else 127
    peak = a.abs().amax(dim=-1)
    scale = torch.where(peak == 0, 1.0, peak / limit)
    q = (a / scale.unsqueeze(-1)).round().clamp(-limit, limit).to(torch.int8).reshape(x.shape)
    if bits == 8:
        return q, scale
    nibbles = q.to(torch.uint8) & 15
    return nibbles[..., 0::2] | (nibbles[..., 1::2] << 4), scale


def unpack(data, bits):
    if bits == 8:
        if data.dtype != torch.int8 or data.shape[-1] != 64:
            raise ValueError("Invalid INT8 payload")
        return data
    if bits != 4 or data.dtype != torch.uint8 or data.shape[-1] != 32:
        raise ValueError("Invalid packed INT4 payload")
    low, high = data & 15, data >> 4
    n = torch.stack((low, high), dim=-1).flatten(-2).to(torch.int16)
    return torch.where(n >= 8, n - 16, n).to(torch.int8)


def dequantize(data, scale, bits, group, dtype=torch.float16):
    q = unpack(data, bits).reshape(*data.shape[:-1], 64 // group, group)
    if scale.dtype != torch.float32 or scale.shape != q.shape[:-1]:
        raise ValueError("Invalid FP32 scale metadata")
    return (q.float() * scale.unsqueeze(-1)).reshape(*data.shape[:-1], 64).to(dtype)


class PackedKVStorage:
    def __init__(self, layout, device):
        self.layout = layout
        def payload(bits):
            return torch.zeros((*layout.scale_shape, layout.payload_width(bits)),
                               device=device, dtype=torch.uint8 if bits == 4 else torch.int8)
        self.keys = payload(layout.key_bits)
        self.values = payload(layout.value_bits)
        # Initialize unused physical slots so masked graph padding is finite.
        self.key_scales = torch.ones((*layout.scale_shape, layout.groups),
                                     device=device, dtype=torch.float32)
        self.value_scales = torch.ones_like(self.key_scales)
        self.device = self.keys.device

    def buffers(self):
        return self.keys, self.values, self.key_scales, self.value_scales

    @property
    def memory_bytes(self):
        return sum(t.numel() * t.element_size() for t in self.buffers())

    def scratch_mapping(self):
        l = self.layout
        start = l.num_blocks * l.block_size
        return torch.arange(start, start + l.scratch_slots, dtype=torch.long, device=self.device)

    def _layer(self, layer):
        if type(layer) is not int or not 0 <= layer < self.layout.layers:
            raise ValueError("Invalid layer")

    def _slots(self, slots):
        if slots.dtype != torch.long or slots.device != self.device:
            raise ValueError("Expected int64 slots on cache device")

    @torch.no_grad()
    def write(self, layer, slots, key, value):
        self._layer(layer)
        self._slots(slots)
        l = self.layout
        expected = (1, l.kv_heads, slots.numel(), 64)
        if (slots.ndim != 1 or key.shape != expected or value.shape != expected
                or key.device != self.device or value.device != self.device
                or key.dtype != torch.float16 or value.dtype != torch.float16):
            raise ValueError("Invalid KV write inputs")
        for x, data, meta, bits in (
            (key, self.keys, self.key_scales, l.key_bits),
            (value, self.values, self.value_scales, l.value_bits)
        ):
            q, s = quantize(x[0].transpose(0, 1), bits, l.group_size)
            data[layer].view(-1, l.kv_heads, l.payload_width(bits)).index_copy_(0, slots, q)
            meta[layer].view(-1, l.kv_heads, l.groups).index_copy_(0, slots, s)

    def gather_tokens(self, layer, slots, dtype=torch.float16):
        self._layer(layer)
        self._slots(slots)
        l = self.layout
        idx = slots.reshape(-1)
        def read(data, meta, bits):
            q = data[layer].view(-1, l.kv_heads, l.payload_width(bits)).index_select(0, idx)
            s = meta[layer].view(-1, l.kv_heads, l.groups).index_select(0, idx)
            return dequantize(q, s, bits, l.group_size, dtype).reshape(*slots.shape, l.kv_heads, 64)
        return read(self.keys, self.key_scales, l.key_bits), read(self.values, self.value_scales, l.value_bits)

    def gather(self, layer, slots):
        if slots.ndim != 1:
            raise ValueError("Expected 1D slots")
        k, v = self.gather_tokens(layer, slots)
        return k.transpose(0, 1).unsqueeze(0), v.transpose(0, 1).unsqueeze(0)


class PackedKVReferenceCache(Int8PagedKVCache):
    # Reuse allocator, prefix COW and scratch reservation, not INT8 native kernels.
    kv_format = "packed_kv"

    def __init__(self, config, num_blocks=1024, block_size=16, device="cuda",
                 dtype=torch.float16, *, mode="int4_g16"):
        if (torch.device(device).type != "cuda" or dtype != torch.float16
                or config.head_dim != 64 or mode not in FORMATS):
            raise ValueError("Packed KV requires CUDA, FP16 compute, D=64 and a supported mode")
        self.mode = mode
        self.config = config
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.device = torch.device(device)
        self.dtype = dtype
        self.allocator = BlockAllocator(num_blocks)
        self.requests = {}
        self.graph_scratch_slots = 0
        self._allocate(0)
        print(f"[Isocline Infer] KV cache: {mode} reference; pool {self.memory_mib:.2f} MiB", flush=True)

    def _allocate(self, scratch):
        k, v, g = FORMATS[self.mode]
        l = PackedKVLayout(self.config.num_hidden_layers, self.num_blocks, self.block_size,
                           self.config.num_key_value_heads, self.config.head_dim, scratch,
                           key_bits=k, value_bits=v, group_size=g)
        self._storage = PackedKVStorage(l, self.device)
        self.device = self._storage.device
        self.keys, self.values, self.key_scales, self.value_scales = self._storage.buffers()

    @property
    def bytes_per_token(self):
        return self._storage.layout.packed_bytes_per_token

    @torch.no_grad()
    def write(self, layer_idx, slots, key, value):
        self._storage.write(layer_idx, slots, key, value)

    def native_decode(self, q, layer_idx, metadata):
        from isocline_infer.models.paged_attention import vectorized_decode_attention
        # Engine rows (including padded graph rows) contain >=1 valid slot.
        # Sanitize invalid indices in fixed-size metadata, no host value reads.
        slots, valid = metadata
        indices = slots.reshape(valid.shape)
        safe = torch.where(valid, indices, 0).reshape(-1)
        return vectorized_decode_attention(q, self, layer_idx, (safe, valid))
