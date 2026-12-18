"""Persistent paged cache layout accounting, independent of PyTorch."""
from dataclasses import dataclass

@dataclass(frozen=True)
class Int8KVLayout:
    layers: int
    num_blocks: int
    block_size: int
    kv_heads: int
    head_dim: int
    scratch_slots: int = 0

    def __post_init__(self):
        if any(type(x) is not int or x<=0 for x in
               (self.layers,self.num_blocks,self.block_size,self.kv_heads,self.head_dim)):
            raise ValueError("Cache dimensions must be positive integers")
        if type(self.scratch_slots) is not int or self.scratch_slots<0:
            raise ValueError("Scratch slots must be a nonnegative integer")

    @property
    def scratch_blocks(self):
        return (self.scratch_slots+self.block_size-1)//self.block_size

    @property
    def physical_blocks(self):
        return self.num_blocks+self.scratch_blocks

    @property
    def physical_slots(self):
        return self.physical_blocks*self.block_size

    @property
    def data_shape(self):
        return (self.layers,self.physical_blocks,self.block_size,self.kv_heads,self.head_dim)

    @property
    def scale_shape(self):
        return self.data_shape[:-1]

    @property
    def fp16_bytes_per_token(self):
        return 2*self.layers*self.kv_heads*self.head_dim*2

    @property
    def int8_bytes_per_token(self):
        return 2*self.layers*self.kv_heads*(self.head_dim+4)

    @property
    def fp16_bytes(self):
        return self.physical_slots*self.fp16_bytes_per_token

    @property
    def int8_bytes(self):
        return self.physical_slots*self.int8_bytes_per_token
