"""Experimental packed W4A8 GEMM for SM86.

Signed symmetric INT4 weights, dynamic INT8 activation rows, INT8 Tensor
Core dot products after in-register nibble unpack. Groupwise weights use
INT32 sums per K group and FP32 rescaling/accumulation. Channelwise mode
uses one INT32 sum over K. No expanded weight matrix in the forward path.
"""
import torch
import triton
import triton.language as tl
from isocline_infer.kernels.w8a8_triton import quantize_activations


@torch.no_grad()
def quantize_weights(weight,*,group_size=128,input_scale=None,chunk_rows=2048):
    """Pack adjacent K values (low nibble first); scales are [groups,N] FP32."""
    if (weight.ndim!=2 or weight.dtype!=torch.float16 or not weight.is_cuda
            or not weight.is_contiguous() or min(weight.shape)<=0 or chunk_rows<=0
            or group_size not in (0,16,32,64,128)):
        raise ValueError("Expected contiguous CUDA FP16 weight, supported groups")
    n,k=weight.shape
    g=k if group_size==0 else group_size
    if k%2 or k%g or k>4864:
        raise ValueError("Unsupported K/group geometry")
    if input_scale is not None and (input_scale.shape!=(k,) or input_scale.device!=weight.device
            or input_scale.dtype!=torch.float32 or not input_scale.is_contiguous()
            or not bool((torch.isfinite(input_scale)&(input_scale>0)).all().item())):
        raise ValueError("Invalid positive input smoothing scale")
    packed=torch.empty((n,k//2),device=weight.device,dtype=torch.uint8)
    scales=torch.empty((k//g,n),device=weight.device,dtype=torch.float32)
    for lo in range(0,n,chunk_rows):
        hi=min(n,lo+chunk_rows)
        w=weight[lo:hi].float()
        if input_scale is not None:
            w=w*input_scale[None,:]
        w=w.reshape(hi-lo,k//g,g)
        peak=w.abs().amax(dim=-1)
        scale=torch.where(peak==0,torch.ones_like(peak),peak/7.)
        q=torch.round(w/scale.unsqueeze(-1)).clamp(-7,7).to(torch.int8).reshape(hi-lo,k)
        lo4=(q[:,0::2].to(torch.int16)&15)
        hi4=(q[:,1::2].to(torch.int16)&15)<<4
        packed[lo:hi].copy_((lo4|hi4).to(torch.uint8))
        scales[:,lo:hi].copy_(scale.t())
    return packed,scales


def unpack_weights(packed):
    """Independent diagnostic helper; never used by the timed GEMM."""
    if packed.ndim!=2 or packed.dtype!=torch.uint8:
        raise ValueError("Expected rank-2 packed nibbles")
    low=(packed&15).to(torch.int16)
    high=(packed>>4).to(torch.int16)
    low=(low^8)-8
    high=(high^8)-8
    return torch.stack((low,high),dim=-1).reshape(packed.shape[0],-1).to(torch.int8)


@triton.jit
def _unpack(W,n,k,N:tl.constexpr,K:tl.constexpr):
    bits=tl.load(W+n[None,:]*(K//2)+k[:,None]//2,
                 (n[None,:]<N)&(k[:,None]<K),other=0).to(tl.int32)
    nib=(bits>>((k[:,None]&1)*4))&15
    return ((nib^8)-8).to(tl.int8)


@triton.jit
def _gemm(A,W,AS,WS,Y,M,N:tl.constexpr,K:tl.constexpr,
          BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr,G:tl.constexpr,
          GROUP_M:tl.constexpr):
    pid=tl.program_id(0)
    pm=tl.cdiv(M,BM)
    pn=tl.cdiv(N,BN)
    group=pid//(GROUP_M*pn)
    first=group*GROUP_M
    size=tl.minimum(pm-first,GROUP_M)
    im=first+(pid%(GROUP_M*pn))%size
    jn=(pid%(GROUP_M*pn))//size
    m=im*BM+tl.arange(0,BM)
    n=jn*BN+tl.arange(0,BN)
    kk=tl.arange(0,BK)
    sa=tl.load(AS+m,m<M,other=0)
    if G==0:
        acc=tl.full((BM,BN),0,tl.int32)
        for i in range(tl.cdiv(K,BK)):
            k=i*BK+kk
            a=tl.load(A+m[:,None]*K+k[None,:],(m[:,None]<M)&(k[None,:]<K),other=0)
            w=_unpack(W,n,k,N,K)
            acc=tl.dot(a,w,acc)
        sw=tl.load(WS+n,n<N,other=0)
        y=acc.to(tl.float32)*sa[:,None]*sw[None,:]
    else:
        acc=tl.full((BM,BN),0,tl.float32)
        for i in range(K//G):
            k=i*G+kk
            # INT8 Tensor Core dot needs at least K32. For G16, zero the
            # upper half of the fragment so the next group cannot leak in.
            a=tl.load(A+m[:,None]*K+k[None,:],
                      (m[:,None]<M)&(k[None,:]<K)&(kk[None,:]<G),other=0)
            w=_unpack(W,n,k,N,K)
            if G < BK:
                w=tl.where(kk[:,None]<G,w,0).to(tl.int8)
            d=tl.dot(a,w,out_dtype=tl.int32)
            sw=tl.load(WS+i*N+n,n<N,other=0)
            acc=acc+d.to(tl.float32)*sw[None,:]
        y=acc*sa[:,None]
    tl.store(Y+m[:,None]*N+n[None,:],y.to(tl.float16),(m[:,None]<M)&(n[None,:]<N))


def linear(x,packed,scales,*,group_size=128,tile=(32,64,128,4,2),
           inverse_scale=None,return_kernel=False):
    if (not x.is_cuda or x.dtype!=torch.float16 or x.ndim<1 or x.numel()==0
            or not x.is_contiguous() or packed.ndim!=2 or packed.dtype!=torch.uint8
            or not packed.is_contiguous() or packed.device!=x.device
            or scales.device!=x.device or scales.dtype!=torch.float32 or not scales.is_contiguous()
            or group_size not in (0,16,32,64,128)):
        raise ValueError("Invalid W4A8 geometry")
    if torch.is_grad_enabled() and x.requires_grad:
        raise RuntimeError("Inference only")
    n,k=packed.shape[0],packed.shape[1]*2
    g=k if group_size==0 else group_size
    if min(n,k)<=0 or k>4864 or k!=x.shape[-1] or k%g or scales.shape!=(k//g,n):
        raise ValueError("Invalid packed K/scales")
    bm,bn,bk,warps,stages=tile
    if (bm not in (16,32,64) or bn not in (32,64,128) or bk not in (32,64,128)
            or (group_size and bk!=max(group_size,32)) or warps not in (4,8) or stages not in (2,3)):
        raise ValueError("Unsupported W4A8 tile")
    a,sa=quantize_activations(x,inverse_scale)
    m=a.shape[0]
    out=torch.empty((m,n),device=x.device,dtype=torch.float16)
    h=_gemm[(triton.cdiv(m,bm)*triton.cdiv(n,bn),)](
        a,packed,sa,scales,out,m,n,k,bm,bn,bk,group_size,8,
        num_warps=warps,num_stages=stages,enable_fp_fusion=False)
    y=out.reshape(*x.shape[:-1],n)
    return (y,h) if return_kernel else y
