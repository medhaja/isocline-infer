"""Experimental SM86 W8A8 paired gate/up GEMM with fused SwiGLU epilogue.

The reference is w8a8_triton.linear followed by packed_swiglu. Reuse the
quantized activation tile for both dots; preserve the two FP16 intermediate
roundings while eliminating the [M,2I] output. No model dispatch yet.
"""
import torch
import triton
import triton.language as tl
from isocline_infer.kernels.w8a8_triton import quantize_activations


# One kernel for every row count.
@triton.jit(do_not_specialize=["M"])
def _fused(A,W,AS,WS,Y,M,K:tl.constexpr,I:tl.constexpr,
           BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr,GROUP_M:tl.constexpr):
    pid=tl.program_id(0)
    pm=tl.cdiv(M,BM)
    pn=tl.cdiv(I,BN)
    group_size=GROUP_M*pn
    group=pid//group_size
    start=group*GROUP_M
    size=tl.minimum(pm-start,GROUP_M)
    im=start+(pid%group_size)%size
    jn=(pid%group_size)//size
    m=im*BM+tl.arange(0,BM)
    n=jn*BN+tl.arange(0,BN)
    kk=tl.arange(0,BK)
    ag=tl.full((BM,BN),0,tl.int32)
    au=tl.full((BM,BN),0,tl.int32)
    for i in range(tl.cdiv(K,BK)):
        k=i*BK+kk
        a=tl.load(A+m[:,None]*K+k[None,:],
                  (m[:,None]<M)&(k[None,:]<K),other=0)
        g=tl.load(W+n[None,:]*K+k[:,None],
                  (n[None,:]<I)&(k[:,None]<K),other=0)
        u=tl.load(W+(n[None,:]+I)*K+k[:,None],
                  (n[None,:]<I)&(k[:,None]<K),other=0)
        ag=tl.dot(a,g,ag)
        au=tl.dot(a,u,au)
    sa=tl.load(AS+m,m<M,other=0)
    sg=tl.load(WS+n,n<I,other=0)
    su=tl.load(WS+I+n,n<I,other=0)
    g=(ag.to(tl.float32)*sa[:,None]*sg[None,:]).to(tl.float16).to(tl.float32)
    u=(au.to(tl.float32)*sa[:,None]*su[None,:]).to(tl.float16).to(tl.float32)
    silu=(g/(1.0+tl.exp(-g))).to(tl.float16).to(tl.float32)
    tl.store(Y+m[:,None]*I+n[None,:],(silu*u).to(tl.float16),
             (m[:,None]<M)&(n[None,:]<I))


def fused_gate_up(x,qweight,scales,*,inverse_scale=None,tile=(32,64,64,4,3),return_kernel=False):
    if torch.is_grad_enabled() and x.requires_grad:
        raise RuntimeError("Inference-only W8A8")
    if (qweight.ndim!=2 or qweight.shape[0]%2 or qweight.shape[0]==0
            or not qweight.is_cuda or qweight.dtype!=torch.int8 or not qweight.is_contiguous()
            or scales.dtype!=torch.float32 or scales.shape!=(qweight.shape[0],)
            or not scales.is_contiguous() or qweight.device!=x.device or scales.device!=x.device
            or x.ndim<1 or x.shape[-1]!=qweight.shape[1]):
        raise ValueError("Invalid packed gate/up inputs")
    bm,bn,bk,warps,stages=tile
    if (bm not in (16,32,64) or bn not in (32,64,128) or bk!=64
            or warps not in (4,8) or stages not in (2,3)):
        raise ValueError("Untested fused tile")
    a,sa=quantize_activations(x,inverse_scale)
    m,k=a.shape
    i=qweight.shape[0]//2
    y=torch.empty((m,i),device=x.device,dtype=torch.float16)
    h=_fused[(triton.cdiv(m,bm)*triton.cdiv(i,bn),)](
        a,qweight,sa,scales,y,m,k,i,bm,bn,bk,8,num_warps=warps,num_stages=stages)
    out=y.reshape(*x.shape[:-1],i)
    return (out,h) if return_kernel else out
