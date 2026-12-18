"""Opt-in INT8 paged data plane, using the existing request allocator and state."""
import os
import torch
from isocline_infer.memory.paged_cache import PagedKVCache
from isocline_infer.memory.block_allocator import BlockAllocator
from isocline_infer.memory.int8_kv_layout import Int8KVLayout
from isocline_infer.memory.int8_kv_reference import Int8PagedKVStorage


class Int8PagedKVCache(PagedKVCache):
    kv_format = "int8"

    def __init__(self, config, num_blocks=1024, block_size=16, device="cuda", dtype=torch.float16):
        if torch.device(device).type!="cuda" or dtype!=torch.float16 or config.head_dim!=64:
            raise ValueError("INT8 paged KV requires CUDA, FP16 compute and head_dim=64")
        self.config=config
        self.num_blocks=num_blocks
        self.block_size=block_size
        self.dtype=dtype
        self.device=torch.device(device)
        self.allocator=BlockAllocator(num_blocks)
        self.requests={}
        self.graph_scratch_slots=0
        # Load before any capture; don't allocate the unused FP16 base pool.
        from isocline_infer.kernels import int8_kv_native
        self._native=int8_kv_native
        with torch.cuda.device(self.device):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Initialize INT8 cache before graph capture")
            int8_kv_native.load_extension()
        self._allocate(0)
        print(f"[Isocline Infer] KV cache: int8 native; persistent pool {self.memory_mib:.2f} MiB",flush=True)

    def _allocate(self,scratch):
        l=Int8KVLayout(self.config.num_hidden_layers,self.num_blocks,self.block_size,
                       self.config.num_key_value_heads,self.config.head_dim,scratch)
        storage=Int8PagedKVStorage(l,self.device)
        self._storage=storage
        self.device=storage.device
        self.keys,self.values,self.key_scales,self.value_scales=storage.buffers()

    @property
    def bytes_per_token(self):
        return self._storage.layout.int8_bytes_per_token

    def reserve_graph_scratch(self,slots):
        if type(slots) is not int or slots<=0 or self.graph_scratch_slots:
            raise ValueError("Invalid or repeated scratch reservation")
        if self.requests or self.allocator.num_used:
            raise RuntimeError("Scratch must be reserved before cache use")
        self._allocate(slots)
        self.graph_scratch_slots=self._storage.layout.scratch_blocks*self.block_size
        return self._storage.scratch_mapping()

    @torch.no_grad()
    def write(self,layer_idx,slots,key,value):
        self._storage._layer(layer_idx)
        self._native.write(key,value,slots,self.keys[layer_idx],self.values[layer_idx],
                             self.key_scales[layer_idx],self.value_scales[layer_idx])

    def gather(self,layer_idx,slots):
        # Chunked prefill and per-segment fallback use the existing FP16
        # grouped attention with *only the requested slots* dequantized.
        return self._storage.gather(layer_idx,slots)

    @torch.no_grad()
    def copy_valid_prefix(self,old_block,new_block,valid):
        if not (0<=old_block<self.num_blocks and 0<=new_block<self.num_blocks
                and 0<valid<=self.block_size):
            raise ValueError("Invalid prefix-copy range")
        if old_block!=new_block:
            for t in self._storage.buffers():
                t[:,new_block,:valid].copy_(t[:,old_block,:valid])

    def native_decode(self,q,layer_idx,metadata):
        self._storage._layer(layer_idx)
        slots,valid=metadata
        if valid.ndim==2 and 1<=valid.shape[1]<=32768:
            return self._native.decode(q,self.keys[layer_idx],self.values[layer_idx],
                self.key_scales[layer_idx],self.value_scales[layer_idx],slots,valid)
        # Only non-native context shapes use the prior reference path.
        from isocline_infer.models.paged_attention import vectorized_decode_attention
        return vectorized_decode_attention(q,self,layer_idx,metadata)


def create_paged_cache(config, num_blocks=1024, block_size=16, device="cuda", dtype=torch.float16):
    mode=os.environ.get("ISOCLINE_INFER_KV_CACHE_DTYPE","fp16")
    if mode=="fp16":
        return PagedKVCache(config,num_blocks,block_size,device,dtype)
    if mode=="int8":
        return Int8PagedKVCache(config,num_blocks,block_size,device,dtype)
    if mode in ("int8_g32","int8_g16"):
        from isocline_infer.memory.int8_group_paged_cache import GroupInt8PagedKVCache
        return GroupInt8PagedKVCache(config,num_blocks,block_size,device,dtype,
                                     group_size=int(mode[6:]))
    if mode in ("int4_g16", "int4_g8", "k8v4_g16", "k4v8_g16"):
        from isocline_infer.memory.packed_kv_reference import PackedKVReferenceCache
        return PackedKVReferenceCache(config,num_blocks,block_size,device,dtype,mode=mode)
    if mode=="k8g8_v4a16":
        backend=os.environ.get("ISOCLINE_INFER_MIXED_KV_DECODE","reference")
        if backend in ("native","dense"):
            from isocline_infer.memory.mixed_kv_native_cache import NativeMixedKVCache
            return NativeMixedKVCache(config,num_blocks,block_size,device,dtype,decode_backend=backend)
        if backend!="reference":
            raise ValueError(f"Unsupported ISOCLINE_INFER_MIXED_KV_DECODE: {backend!r}")
    if mode in ("k8g16_v4s8", "k8g16_v4s4", "k8g16_v4a16", "k8g16_v4a8",
                "k8g8_v4a16", "k8g32_v4a8"):
        from isocline_infer.memory.mixed_kv_reference import MixedKVReferenceCache
        return MixedKVReferenceCache(config,num_blocks,block_size,device,dtype,mode=mode)
    raise ValueError(f"Unsupported ISOCLINE_INFER_KV_CACHE_DTYPE: {mode!r}")
