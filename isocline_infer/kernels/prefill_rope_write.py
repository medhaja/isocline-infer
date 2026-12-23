"""Fused legacy FP16 RoPE and physical KV append for trusted prefill batches.

Q/K/V are token-major projection views, but only rotated Q is materialized.
K is rotated directly into the physical slot; V is copied unchanged.
Keep both intermediate FP16 products and the final FP16 sum, no FMA.
"""
import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["T"],do_not_specialize_on_alignment=["SLOTS"])
def _rope_write(Q,K,V,C,S,SLOTS,QOUT,KC,VC,T,CAP:tl.constexpr,BLOCK:tl.constexpr):
    i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    token=i//1024
    h=i//64%16
    d=i%64
    valid=token<T
    is_q=h<14
    kh=tl.maximum(h-14,0)
    qindex=token*896+h*64+d
    kindex=token*128+kh*64+d
    rotated_d=(d+32)%64
    qa=tl.load(Q+qindex,valid&is_q,other=0)
    qb=tl.load(Q+qindex-d+rotated_d,valid&is_q,other=0)
    ka=tl.load(K+kindex,valid&~is_q,other=0)
    kb=tl.load(K+kindex-d+rotated_d,valid&~is_q,other=0)
    a=tl.where(is_q,qa,ka).to(tl.float32)
    b=tl.where(is_q,qb,kb).to(tl.float32)
    b=tl.where(d<32,-b,b)
    c=tl.load(C+token*64+d,valid,other=0).to(tl.float32)
    s=tl.load(S+token*64+d,valid,other=0).to(tl.float32)
    first=(a*c).to(tl.float16).to(tl.float32)
    second=(b*s).to(tl.float16).to(tl.float32)
    y=(first+second).to(tl.float16)
    tl.store(QOUT+qindex,y,valid&is_q)
    slot=tl.load(SLOTS+token,valid&~is_q,other=0)
    ok=valid&~is_q&(slot>=0)&(slot<CAP)
    vv=tl.load(V+kindex,valid&~is_q,other=0)
    dst=slot*128+kh*64+d
    tl.store(KC+dst,y,ok)
    tl.store(VC+dst,vv,ok)


def rope_write(q,k,v,cos,sin,slots,keys,values):
    """Trusted unique allocator-owned physical write slots; no host reads."""
    if q.ndim!=4:
        raise ValueError("Expected token-major Q projection")
    t=q.shape[2]
    if (not 1<=t<=4096 or q.shape!=(1,14,t,64) or q.stride()[1:]!=(64,896,1)
            or k.shape!=(1,2,t,64) or v.shape!=k.shape
            or k.stride()[1:]!=(64,128,1) or v.stride()[1:]!=(64,128,1)
            or cos.shape!=(1,1,t,64) or sin.shape!=cos.shape
            or not cos.is_contiguous() or not sin.is_contiguous()
            or slots.shape!=(t,) or slots.dtype!=torch.long or not slots.is_contiguous()
            or keys.ndim!=4 or keys.shape[1:]!=(16,2,64) or keys.shape!=values.shape
            or not keys.is_contiguous() or not values.is_contiguous() or keys.shape[0]<=0
            or not q.is_cuda or q.dtype!=torch.float16
            or any(x.dtype!=q.dtype or x.device!=q.device for x in (k,v,cos,sin,keys,values))
            or slots.device!=q.device or torch.is_grad_enabled()
            or torch.cuda.get_device_capability(q.device)!=(8,6)):
        raise ValueError("Unsupported fused prefill RoPE/KV geometry")
    # Preserve the projection's token-major storage and logical head view.
    out=torch.empty((1,t,14,64),device=q.device,dtype=q.dtype).transpose(1,2)
    _rope_write[(triton.cdiv(t*1024,256),)](q,k,v,cos,sin,slots,out,keys,values,t,
                                          keys.shape[0]*16,256,num_warps=4,
                                          enable_fp_fusion=False)
    return out
