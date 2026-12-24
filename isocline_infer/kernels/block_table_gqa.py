"""Experimental SM86 direct block-table GQA, without dense KV gathers.

One CTA per (request, KV head). Seven Qwen query heads reuse each KV head.
Trusted scheduler-owned physical block IDs, logical lengths and block size 16.
No serving dispatch or graph policy changes. FP16 legacy rounding stages are
preserved, but reduction order is not guaranteed bitwise equal to PyTorch.
"""
import os

import torch
import triton
import triton.language as tl


# The row count changes on almost every prompt step. Keep it (and the head
# stride derived from it) a runtime argument: as a constant it compiled a new
# kernel, about 0.3 s, for each new row count in the middle of serving.
# TABLE and LENS are views into packed metadata with varying alignment.
@triton.jit(do_not_specialize=["B","QH64"],do_not_specialize_on_alignment=["TABLE","LENS"])
def _block_gqa(Q,K,V,TABLE,LENS,Y,B,QH64,NB:tl.constexpr,CAP:tl.constexpr,
               QR:tl.constexpr,QD:tl.constexpr,T:tl.constexpr):
    r=tl.program_id(0)
    h=tl.program_id(1)
    g=tl.arange(0,16)
    d=tl.arange(0,64)
    j=tl.arange(0,T)
    length=tl.load(LENS+r)
    valid=(j<length)&(j//16<NB)
    block=tl.load(TABLE+r*NB+j//16,valid,other=0)
    safe=valid&(block>=0)&(block<CAP)
    slot=block*16+j%16
    # Head stride in units of 64 elements, so vector loads stay provably aligned.
    q=tl.load(Q+(h*7+g[:,None])*QH64*64+r*QR+d[None,:]*QD,
              g[:,None]<7,other=0)
    k=tl.load(K+slot[None,:]*128+h*64+d[:,None],safe[None,:],other=0)
    x=tl.dot(q,k,out_dtype=tl.float32)
    x=(x.to(tl.float16).to(tl.float32)*0.125).to(tl.float16).to(tl.float32)
    x=tl.where(safe[None,:],x,-float("inf"))
    p=tl.exp(x-tl.max(x,axis=1)[:,None])
    p=(p/tl.sum(p,axis=1)[:,None]).to(tl.float16)
    v=tl.load(V+slot[:,None]*128+h*64+d[None,:],safe[:,None],other=0)
    out=tl.dot(p,v,out_dtype=tl.float32)
    tl.store(Y+((h*7+g[:,None])*B+r)*64+d[None,:],out.to(tl.float16),
             g[:,None]<7)


# _block_gqa needs 80 KiB of shared memory per program at 512 tokens, so an SM
# holds one program and idles while it waits for memory. This version walks the
# real length in pieces of T tokens: about 21 KiB at T=64, no work for padding,
# and Triton fetches the next piece while computing the current one. The softmax
# is accumulated in FP32, so it rounds less often but not bitwise equally.
@triton.jit(do_not_specialize=["B","QH64"],do_not_specialize_on_alignment=["TABLE","LENS"])
def _block_gqa_loop(Q,K,V,TABLE,LENS,Y,B,QH64,NB:tl.constexpr,
                    QR:tl.constexpr,QD:tl.constexpr,T:tl.constexpr):
    r=tl.program_id(0)
    h=tl.program_id(1)
    g=tl.arange(0,16)
    d=tl.arange(0,64)
    j=tl.arange(0,T)
    length=tl.load(LENS+r).to(tl.int32)
    length=tl.where(length<NB*16,length,NB*16)
    q=tl.load(Q+(h*7+g[:,None])*QH64*64+r*QR+d[None,:]*QD,
              g[:,None]<7,other=0)
    peak=tl.full((16,),-float("inf"),tl.float32)
    total=tl.zeros((16,),tl.float32)
    out=tl.zeros((16,64),tl.float32)
    for s in range(0,length,T):
        valid=s+j<length
        slot=tl.load(TABLE+r*NB+(s+j)//16,valid,other=0)*16+j%16
        k=tl.load(K+slot[None,:]*128+h*64+d[:,None],valid[None,:],other=0)
        x=tl.dot(q,k,out_dtype=tl.float32)*0.125
        x=tl.where(valid[None,:],x,-float("inf"))
        top=tl.maximum(peak,tl.max(x,axis=1))
        keep=tl.exp(peak-top)
        p=tl.exp(x-top[:,None])
        total=total*keep+tl.sum(p,axis=1)
        v=tl.load(V+slot[:,None]*128+h*64+d[None,:],valid[:,None],other=0)
        out=out*keep[:,None]+tl.dot(p.to(tl.float16),v,out_dtype=tl.float32)
        peak=top
    tl.store(Y+((h*7+g[:,None])*B+r)*64+d[None,:],
             (out/total[:,None]).to(tl.float16),g[:,None]<7)


LOOP_FLAG="ISOCLINE_INFER_BLOCK_GQA_LOOP"
LOOPS={"0":None,**{f"{t}x{w}":(t,w) for t,w in ((32,4),(64,4),(64,8),(128,4),(128,8))}}


def loop_shape():
    """(tokens per piece, warps), or None for the single-pass kernel."""
    value=os.environ.get(LOOP_FLAG,"0")
    if value not in LOOPS:
        raise ValueError(f"{LOOP_FLAG} must be one of {', '.join(LOOPS)}")
    return LOOPS[value]


def block_table_gqa(q,k,v,table,lengths,*,warps=4):
    """K/V shape [physical_blocks,16,2,64]; q [1,14,rows,64].

    Metadata must describe at least one initialized valid token in every
    row with no duplicate logical writes. No device metadata readback.
    Only validated trusted metadata should ever call this prototype.
    """
    if table.ndim!=2:
        raise ValueError("Expected a rectangular block table")
    b,nb=table.shape
    from isocline_infer.models.block_table_decode import supported_geometry
    wide = b > 256 and supported_geometry(b,nb*16,16)
    if (not (1<=b<=256 or wide) or not 1<=nb<=32 or warps not in (4,8)
            or q.shape!=(1,14,b,64) or k.ndim!=4 or k.shape[1:]!=(16,2,64)
            or k.shape!=v.shape or k.shape[0]<=0
            or not q.is_cuda or q.dtype!=torch.float16 or k.dtype!=q.dtype or v.dtype!=q.dtype
            or k.device!=q.device or v.device!=q.device
            or not k.is_contiguous() or not v.is_contiguous()
            or table.dtype!=torch.long or lengths.dtype!=torch.long or lengths.shape!=(b,)
            or table.device!=q.device or lengths.device!=q.device
            or not table.is_contiguous() or not lengths.is_contiguous()
            or torch.cuda.get_device_capability(q.device)!=(8,6)
            or torch.is_grad_enabled()):
        raise ValueError("Unsupported block-table GQA geometry or inference state")
    if q.stride(1)%64:
        raise ValueError("Unsupported query head stride")
    y=torch.empty((1,14,b,64),device=q.device,dtype=q.dtype)
    loop=loop_shape()
    if loop is not None:
        _block_gqa_loop[(b,2)](q,k,v,table,lengths,y,b,q.stride(1)//64,nb,
                               q.stride(2),q.stride(3),loop[0],num_warps=loop[1])
        return y
    _block_gqa[(b,2)](q,k,v,table,lengths,y,b,q.stride(1)//64,nb,k.shape[0],
                      q.stride(2),q.stride(3),
                      max(16,triton.next_power_of_2(nb*16)),num_warps=warps)
    return y
