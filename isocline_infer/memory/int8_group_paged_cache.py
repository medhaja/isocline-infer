"""Opt-in INT8 groupwise KV cache; shares M3B allocator/COW/scratch protocol."""
import os
import torch
from isocline_infer.memory.block_allocator import BlockAllocator
from isocline_infer.memory.int8_kv_layout import Int8KVLayout
from isocline_infer.memory.int8_paged_cache import Int8PagedKVCache
from isocline_infer.kernels import int8_kv_group as native

class GroupStorage:
    def __init__(self,layout,group_size,device):
        if layout.head_dim!=64 or group_size not in (16,32):
            raise ValueError("Expected head dim 64; group 16 or 32")
        self.layout=layout
        self.groups=64//group_size
        self.keys=torch.empty(layout.data_shape,device=device,dtype=torch.int8)
        self.values=torch.empty_like(self.keys)
        self.key_scales=torch.empty((*layout.scale_shape,self.groups),device=device,dtype=torch.float32)
        self.value_scales=torch.empty_like(self.key_scales)
        self.device=self.keys.device
    def buffers(self):
        return self.keys,self.values,self.key_scales,self.value_scales
    @property
    def memory_bytes(self):
        return sum(t.numel()*t.element_size() for t in self.buffers())
    def _layer(self,layer):
        if type(layer) is not int or not 0<=layer<self.layout.layers:raise ValueError("Invalid layer")
    def scratch_mapping(self):
        l=self.layout;start=l.num_blocks*l.block_size
        return torch.arange(start,start+l.scratch_slots,device=self.device,dtype=torch.long)


class GroupInt8PagedKVCache(Int8PagedKVCache):
    # Keep kv_format inherited "int8", so the existing dispatcher and
    # prefix COW branch route both grouped formats through their methods.
    def __init__(self,config,num_blocks=1024,block_size=16,device="cuda",dtype=torch.float16,*,group_size=32,decode_backend=None):
        if torch.device(device).type!="cuda" or dtype!=torch.float16 or config.head_dim!=64:
            raise ValueError("Grouped INT8 KV requires CUDA, FP16 compute, head_dim=64")
        if group_size not in (16,32):raise ValueError("Unsupported INT8 KV group")
        self.group_size=group_size
        self.decode_backend=decode_backend or os.environ.get("ISOCLINE_INFER_INT8_KV_DECODE","native")
        if self.decode_backend not in ("native","dense"):raise ValueError("Expected native or dense decode")
        self.config=config;self.num_blocks=num_blocks;self.block_size=block_size
        self.device=torch.device(device);self.dtype=dtype
        self.allocator=BlockAllocator(num_blocks);self.requests={};self.graph_scratch_slots=0
        self._native=native
        with torch.cuda.device(self.device):
            if torch.cuda.is_current_stream_capturing():raise RuntimeError("Initialize grouped KV before capture")
            native.load_extension()
        self._allocate(0)
        print(f"[Isocline Infer] KV cache: int8_g{group_size} {self.decode_backend}; persistent pool {self.memory_mib:.2f} MiB",flush=True)

    def _allocate(self,scratch):
        l=Int8KVLayout(self.config.num_hidden_layers,self.num_blocks,self.block_size,
                       self.config.num_key_value_heads,self.config.head_dim,scratch)
        self._storage=GroupStorage(l,self.group_size,self.device)
        self.device=self._storage.device
        self.keys,self.values,self.key_scales,self.value_scales=self._storage.buffers()

    @property
    def bytes_per_token(self):
        l=self._storage.layout
        return 2*l.layers*l.kv_heads*(64+4*(64//self.group_size))

    def gather(self,layer_idx,slots):
        self._storage._layer(layer_idx)
        return native.gather(self.keys[layer_idx],self.values[layer_idx],self.key_scales[layer_idx],self.value_scales[layer_idx],slots)

    def native_decode(self,q,layer_idx,metadata):
        if self.decode_backend=="dense":
            from isocline_infer.models.paged_attention import vectorized_decode_attention
            # Existing engine ensures each decode row has at least one valid slot,
            # including graph dummy rows. Preserve its FP16 attention semantics.
            return vectorized_decode_attention(q,self,layer_idx,metadata)
        return super().native_decode(q,layer_idx,metadata)
