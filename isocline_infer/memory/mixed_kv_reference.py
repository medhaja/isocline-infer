"""M4B quality-first K8/V4 reference with independent K/V groups and metadata.

FP16 metadata is storage only; quantization and reconstruction use FP32.
Value affine quantization uses unsigned 0..15 and a per-group minimum.
No native CUDA kernels or default changes.
"""
from dataclasses import dataclass
import torch
from isocline_infer.memory.int8_kv_layout import Int8KVLayout
from isocline_infer.memory.block_allocator import BlockAllocator
from isocline_infer.memory.packed_kv_reference import PackedKVReferenceCache


@dataclass(frozen=True)
class FieldSpec:
    bits: int
    group: int
    affine: bool = False
    meta_bytes: int = 2

    def __post_init__(self):
        if (self.bits not in (4, 8) or self.group not in (4, 8, 16, 32)
                or self.meta_bytes not in (2, 4) or (self.affine and self.bits != 4)):
            raise ValueError("Unsupported field format")

    @property
    def groups(self):
        return 64 // self.group

    @property
    def width(self):
        return 64 * self.bits // 8

    @property
    def dtype(self):
        return torch.float16 if self.meta_bytes == 2 else torch.float32

    @property
    def bytes_per_head(self):
        return self.width + self.groups * self.meta_bytes * (2 if self.affine else 1)


# Keep K at eight bits. Test a few independent group-size/metadata tradeoffs,
# all strictly smaller than validated INT8 G32 (144 B/head/token for K+V).
K16 = FieldSpec(8, 16)
K8 = FieldSpec(8, 8)
K32 = FieldSpec(8, 32, meta_bytes=4)
FORMATS = {
    "k8g16_v4s8": (K16, FieldSpec(4, 8)),
    "k8g16_v4s4": (K16, FieldSpec(4, 4)),
    "k8g16_v4a16": (K16, FieldSpec(4, 16, affine=True)),
    "k8g16_v4a8": (K16, FieldSpec(4, 8, affine=True)),
    "k8g8_v4a16": (K8, FieldSpec(4, 16, affine=True)),
    "k8g32_v4a8": (K32, FieldSpec(4, 8, affine=True)),
}


@dataclass(frozen=True)
class MixedKVLayout(Int8KVLayout):
    mode: str = "k8g16_v4a8"

    def __post_init__(self):
        super().__post_init__()
        if self.head_dim != 64 or self.mode not in FORMATS:
            raise ValueError("Expected D=64 and a supported mixed format")

    @property
    def specs(self):
        return FORMATS[self.mode]

    @property
    def bytes_per_head_token(self):
        return sum(s.bytes_per_head for s in self.specs)

    @property
    def mixed_bytes_per_token(self):
        return self.layers * self.kv_heads * self.bytes_per_head_token

    @property
    def mixed_bytes(self):
        return self.physical_slots * self.mixed_bytes_per_token


def quantize_field(x, spec):
    if x.dtype != torch.float16 or x.shape[-1] != 64:
        raise ValueError("Expected finite FP16 vectors of width 64")
    a = x.float().reshape(*x.shape[:-1], spec.groups, spec.group)
    offset = None
    if spec.affine:
        lo = a.amin(-1)
        span = a.amax(-1) - lo
        scale = torch.where(span == 0, 1., span / 15.)
        offset = lo.to(spec.dtype)
        residual = a - offset.float().unsqueeze(-1)
        qlo, qhi = 0, 15
    else:
        qhi = 7 if spec.bits == 4 else 127
        qlo = -qhi
        peak = a.abs().amax(-1)
        scale = torch.where(peak == 0, 1., peak / qhi)
        residual = a
    # Avoid zero after downcasting subnormal scales. Quantize against stored
    # metadata, not a different FP32 scale, so decoding is self-consistent.
    if spec.meta_bytes == 2:
        scale = scale.clamp_min(2.0**-24)
    scale = scale.to(spec.dtype)
    q = (residual / scale.float().unsqueeze(-1)).round().clamp(qlo, qhi)
    q = q.to(torch.int8).reshape(x.shape)
    if spec.bits == 4:
        nib = q.to(torch.uint8) & 15
        q = nib[..., ::2] | (nib[..., 1::2] << 4)
    return q, scale, offset


def unpack_field(data, spec):
    if spec.bits == 8:
        return data
    q = torch.stack((data & 15, data >> 4), dim=-1).flatten(-2).to(torch.int16)
    if not spec.affine:
        q = torch.where(q >= 8, q - 16, q)
    return q


def dequantize_field(data, scale, offset, spec, dtype=torch.float16):
    q = unpack_field(data, spec).reshape(*data.shape[:-1], spec.groups, spec.group)
    if scale.shape != q.shape[:-1] or scale.dtype != spec.dtype:
        raise ValueError("Invalid scale metadata")
    if spec.affine:
        if offset is None or offset.shape != scale.shape or offset.dtype != scale.dtype:
            raise ValueError("Invalid affine offset metadata")
    elif offset is not None:
        raise ValueError("Unexpected affine offset")
    y = q.float() * scale.float().unsqueeze(-1)
    if offset is not None:
        y = y + offset.float().unsqueeze(-1)
    # FP16 metadata rounding can overshoot a finite FP16 endpoint slightly.
    return y.reshape(*data.shape[:-1], 64).clamp(-65504., 65504.).to(dtype)


class MixedKVStorage:
    def __init__(self, layout, device):
        self.layout = layout
        k, v = layout.specs
        def alloc(s):
            p = torch.zeros((*layout.scale_shape, s.width), device=device,
                            dtype=torch.int8 if s.bits == 8 else torch.uint8)
            scale = torch.ones((*layout.scale_shape, s.groups), device=device, dtype=s.dtype)
            offset = torch.zeros_like(scale) if s.affine else None
            return p, scale, offset
        self.keys, self.key_scales, self.key_offsets = alloc(k)
        self.values, self.value_scales, self.value_offsets = alloc(v)
        self.device = self.keys.device

    def buffers(self):
        return tuple(t for t in (self.keys, self.values, self.key_scales,
                                  self.value_scales, self.key_offsets, self.value_offsets)
                     if t is not None)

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

    def fields(self):
        k, v = self.layout.specs
        return ((self.keys, self.key_scales, self.key_offsets, k),
                (self.values, self.value_scales, self.value_offsets, v))

    @torch.no_grad()
    def write(self, layer, slots, key, value):
        self._layer(layer)
        self._slots(slots)
        h = self.layout.kv_heads
        shape = (1, h, slots.numel(), 64)
        if (slots.ndim != 1 or key.shape != shape or value.shape != shape or
                key.dtype != torch.float16 or value.dtype != torch.float16 or
                key.device != self.device or value.device != self.device):
            raise ValueError("Invalid KV write inputs")
        for x, (data, scales, offsets, spec) in zip((key, value), self.fields()):
            q, s, m = quantize_field(x[0].transpose(0, 1), spec)
            data[layer].view(-1, h, spec.width).index_copy_(0, slots, q)
            scales[layer].view(-1, h, spec.groups).index_copy_(0, slots, s)
            if offsets is not None:
                offsets[layer].view(-1, h, spec.groups).index_copy_(0, slots, m)

    def gather_tokens(self, layer, slots, dtype=torch.float16):
        self._layer(layer)
        self._slots(slots)
        h = self.layout.kv_heads
        idx = slots.reshape(-1)
        out = []
        for data, scales, offsets, spec in self.fields():
            q = data[layer].view(-1, h, spec.width).index_select(0, idx)
            s = scales[layer].view(-1, h, spec.groups).index_select(0, idx)
            m = None if offsets is None else offsets[layer].view(-1, h, spec.groups).index_select(0, idx)
            out.append(dequantize_field(q, s, m, spec, dtype).reshape(*slots.shape, h, 64))
        return tuple(out)

    def gather(self, layer, slots):
        if slots.ndim != 1:
            raise ValueError("Expected 1D slots")
        k, v = self.gather_tokens(layer, slots)
        return k.transpose(0, 1).unsqueeze(0), v.transpose(0, 1).unsqueeze(0)


class MixedKVReferenceCache(PackedKVReferenceCache):
    # Reuse M4A decode, allocator, scratch and prefix COW; copy every buffer,
    # including optional affine offsets. The cache's mode never changes.
    def __init__(self, config, num_blocks=1024, block_size=16, device="cuda",
                 dtype=torch.float16, *, mode="k8g16_v4a8"):
        if (torch.device(device).type != "cuda" or dtype != torch.float16 or
                config.head_dim != 64 or mode not in FORMATS):
            raise ValueError("Mixed KV requires CUDA, FP16 compute, D=64 and a supported format")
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
        l = MixedKVLayout(self.config.num_hidden_layers, self.num_blocks, self.block_size,
                          self.config.num_key_value_heads, self.config.head_dim, scratch,
                          mode=self.mode)
        s = self._storage = MixedKVStorage(l, self.device)
        self.device = s.device
        self.keys, self.values = s.keys, s.values
        self.key_scales, self.value_scales = s.key_scales, s.value_scales
        self.key_offsets, self.value_offsets = s.key_offsets, s.value_offsets

    @property
    def bytes_per_token(self):
        return self._storage.layout.mixed_bytes_per_token
