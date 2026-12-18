"""Conservative post-load FP16 KV block budget (128-dim heads supported)."""
from dataclasses import dataclass

MiB=1024**2

@dataclass(frozen=True)
class FP16BlockPlan:
    num_blocks:int
    capacity_tokens:int
    bytes_per_token:int
    pool_bytes:int
    free_bytes:int
    reserve_bytes:int
    graph_scratch_tokens:int


def plan_fp16_blocks(config,free_bytes,*,target_tokens=4096,minimum_tokens=1024,
                     block_size=16,reserve_mib=768,fraction=.75,graph_scratch_tokens=32):
    if not (type(block_size) is int and block_size>0 and
            0<minimum_tokens<=target_tokens and free_bytes>=0 and
            reserve_mib>=0 and 0<fraction<=1 and graph_scratch_tokens>=0):
        raise ValueError("Invalid KV budget")
    bpt=2*2*config.num_hidden_layers*config.num_key_value_heads*config.head_dim
    if bpt<=0:raise ValueError("Invalid model geometry")
    reserve=int(reserve_mib*MiB)
    scratch=((graph_scratch_tokens+block_size-1)//block_size)*block_size
    usable=max(0,int((free_bytes-reserve)*fraction)-scratch*bpt)
    blocks=min(target_tokens//block_size,usable//(block_size*bpt))
    if blocks*block_size<minimum_tokens:
        raise MemoryError(f"Insufficient free VRAM for {minimum_tokens} FP16 KV tokens after reserve")
    return FP16BlockPlan(blocks,blocks*block_size,bpt,blocks*block_size*bpt,
                         free_bytes,reserve,scratch)
