"""Isolated, graph-compatible reference INT8 paged KV storage, not engine integration.

Independent symmetric per-token, per-KV-head K/V scales in FP32; signed int8
[-127,127]. Valid input is finite FP16. No host synchronizations or scalar GPU
reads inside write, gather or decode. The caller must own unique writable slots
and provide valid initialized blocks; allocator and prefix ownership are external.
"""
import torch
from isocline_infer.memory.int8_kv_layout import Int8KVLayout


def quantize_vectors(x):
    if x.ndim<1 or x.shape[-1]<=0 or x.dtype!=torch.float16:
        raise ValueError("Expected nonempty FP16 vectors")
    f=x.float()
    a=f.abs().amax(dim=-1)
    scale=torch.where(a==0,torch.ones_like(a),a/127.0)
    q=(f/scale.unsqueeze(-1)).round().clamp(-127,127).to(torch.int8)
    return q,scale


def dequantize_vectors(q,scale,*,dtype=torch.float16):
    if q.dtype!=torch.int8 or scale.dtype!=torch.float32 or q.shape[:-1]!=scale.shape or q.device!=scale.device:
        raise ValueError("Invalid int8 data/FP32 scales")
    return (q.float()*scale.unsqueeze(-1)).to(dtype)


def paged_slots(block_tables,context_lens,block_size,physical_blocks):
    """Fixed-shape logical to physical mapping, safe for padded rows and -1 blocks."""
    if (block_tables.ndim!=2 or context_lens.ndim!=1 or
        block_tables.shape[0]!=context_lens.shape[0] or block_tables.shape[1]==0 or
        block_tables.dtype not in (torch.int32,torch.int64) or
        context_lens.dtype not in (torch.int32,torch.int64) or
        block_tables.device!=context_lens.device or block_size<=0 or physical_blocks<=0):
        raise ValueError("Invalid block table/context metadata")
    offsets=torch.arange(block_size,device=block_tables.device,dtype=torch.long)
    pos=torch.arange(block_tables.shape[1]*block_size,device=block_tables.device)
    blocks=block_tables.long()
    valid_blocks=(blocks>=0)&(blocks<physical_blocks)
    safe_blocks=torch.where(valid_blocks,blocks,0)
    slots=(safe_blocks.unsqueeze(-1)*block_size+offsets).reshape(blocks.shape[0],-1)
    valid=(pos.unsqueeze(0)<context_lens.unsqueeze(1)) & valid_blocks.repeat_interleave(block_size,dim=1)
    return slots,valid


def reference_gqa_decode(query,keys,values,valid):
    """Dense FP32 reference over already gathered K/V; not a fused kernel.

    query [B,Hq,D], keys/values [B,T,Hkv,D], valid [B,T]. Empty padded rows -> zero.
    """
    if (query.ndim!=3 or keys.ndim!=4 or keys.shape!=values.shape or
        query.shape[0]!=keys.shape[0] or query.shape[-1]!=keys.shape[-1] or
        keys.shape[1]<=0 or keys.shape[2]<=0 or query.shape[1]%keys.shape[2] or
        valid.dtype!=torch.bool or valid.shape!=keys.shape[:2] or
        query.device!=keys.device or query.device!=values.device or query.device!=valid.device):
        raise ValueError("Invalid GQA inputs")
    b,hq,d=query.shape
    h=keys.shape[2];groups=hq//h
    mask=valid[:,None,None,:]
    # Never allow stale/uninitialized masked cache data to enter matmul.
    keep=valid[:,:,None,None]
    k=torch.where(keep,keys.float(),0)
    v=torch.where(keep,values.float(),0)
    q=query.float().reshape(b,h,groups,d)
    logits=torch.einsum("bhgd,bthd->bhgt",q,k)*(d**-0.5)
    logits=logits.masked_fill(~mask,float("-inf"))
    has_any=mask.any(dim=-1,keepdim=True)
    logits=torch.where(has_any,logits,0)
    p=torch.softmax(logits,dim=-1)
    p=torch.where(mask,p,0)
    return torch.einsum("bhgt,bthd->bhgd",p,v).reshape_as(query).to(query.dtype)


class Int8PagedKVStorage:
    """Standalone data plane. No existing cache class or model is modified."""
    def __init__(self,layout,device="cuda"):
        if not isinstance(layout,Int8KVLayout):
            raise TypeError("Expected Int8KVLayout")
        self.layout=layout
        self.keys=torch.empty(layout.data_shape,device=device,dtype=torch.int8)
        self.values=torch.empty_like(self.keys)
        self.key_scales=torch.empty(layout.scale_shape,device=device,dtype=torch.float32)
        self.value_scales=torch.empty_like(self.key_scales)
        self.device=self.keys.device

    @property
    def memory_bytes(self):
        return sum(t.numel()*t.element_size() for t in self.buffers())

    def buffers(self):
        return self.keys,self.values,self.key_scales,self.value_scales

    def scratch_mapping(self):
        """Request only the reserved slots, outside the public allocator's range."""
        start=self.layout.num_blocks*self.layout.block_size
        return torch.arange(start,start+self.layout.scratch_slots,device=self.device,dtype=torch.long)

    def _layer(self,layer):
        if type(layer) is not int or not 0<=layer<self.layout.layers:
            raise ValueError("Invalid layer")

    def _slots(self,slots):
        if slots.dtype!=torch.long or slots.device!=self.device:
            raise ValueError("Slots must be int64 on the cache device")

    @torch.no_grad()
    def write_tokens(self,layer,slots,key,value):
        """Write [T,Hkv,D] to unique physical int64 slots [T]."""
        self._layer(layer);self._slots(slots)
        l=self.layout;expected=(slots.numel(),l.kv_heads,l.head_dim)
        if (slots.ndim!=1 or key.shape!=expected or value.shape!=expected or
            key.dtype!=torch.float16 or value.dtype!=torch.float16 or
            key.device!=self.device or value.device!=self.device):
            raise ValueError("Invalid KV write inputs")
        k,ks=quantize_vectors(key);v,vs=quantize_vectors(value)
        self.keys[layer].view(-1,l.kv_heads,l.head_dim).index_copy_(0,slots,k)
        self.values[layer].view(-1,l.kv_heads,l.head_dim).index_copy_(0,slots,v)
        self.key_scales[layer].view(-1,l.kv_heads).index_copy_(0,slots,ks)
        self.value_scales[layer].view(-1,l.kv_heads).index_copy_(0,slots,vs)

    def write(self,layer,slots,key,value):
        """Single request compatibility helper: [1,Hkv,T,D] -> paged storage."""
        l=self.layout
        if key.shape!=(1,l.kv_heads,slots.numel(),l.head_dim) or value.shape!=key.shape:
            raise ValueError("Invalid single-request write shape")
        self.write_tokens(layer,slots,key[0].transpose(0,1),value[0].transpose(0,1))

    def gather_tokens(self,layer,slots,*,dtype=torch.float16):
        """Read initialized physical slots of arbitrary fixed shape -> [...,Hkv,D]."""
        self._layer(layer);self._slots(slots)
        l=self.layout;idx=slots.reshape(-1)
        shape=(*slots.shape,l.kv_heads,l.head_dim)
        def gather(q,s):
            a=q[layer].view(-1,l.kv_heads,l.head_dim).index_select(0,idx)
            sc=s[layer].view(-1,l.kv_heads).index_select(0,idx)
            return dequantize_vectors(a,sc,dtype=dtype).view(shape)
        return gather(self.keys,self.key_scales),gather(self.values,self.value_scales)

    def gather(self,layer,slots):
        if slots.ndim!=1:raise ValueError("Expected 1D slots")
        k,v=self.gather_tokens(layer,slots)
        return k.transpose(0,1).unsqueeze(0),v.transpose(0,1).unsqueeze(0)

    @torch.no_grad()
    def copy_block(self,src,dst):
        """COW data copy: all layers and both scale arrays, no requantization."""
        n=self.layout.physical_blocks
        if any(type(i) is not int or not 0<=i<n for i in (src,dst)):
            raise ValueError("Invalid physical block ID")
        if src!=dst:
            for t in self.buffers():
                t[:,dst].copy_(t[:,src])

    @torch.no_grad()
    def decode(self,layer,query,block_tables,context_lens):
        """Gather/dequantize and run reference GQA at fixed metadata capacity."""
        l=self.layout
        slots,valid=paged_slots(block_tables,context_lens,l.block_size,l.physical_blocks)
        keys,values=self.gather_tokens(layer,slots,dtype=torch.float32)
        return reference_gqa_decode(query,keys,values,valid)
