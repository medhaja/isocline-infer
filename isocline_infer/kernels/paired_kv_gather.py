"""Experimental CUDA Graph-safe paired K/V gather and direct GQA for SM86.

The gather path preserves original FP16 values exactly. The direct path
preserves the legacy FP16 score/probability rounding stages, but its softmax
and matrix multiplication reductions may differ. Neither path is dispatched
by the serving engine. Physical slots are trusted scheduler metadata.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _gather_pair(K,V,S,OK,OV,N:tl.constexpr,W:tl.constexpr,CAP:tl.constexpr,
                 BR:tl.constexpr,HEAD_MAJOR:tl.constexpr):
    r=tl.program_id(0)*BR+tl.arange(0,BR)
    c=tl.arange(0,128)
    slot=tl.load(S+r,r<N,other=0)
    valid=(r<N)&(slot>=0)&(slot<CAP)
    src=slot[:,None]*128+c[None,:]
    k=tl.load(K+src,valid[:,None],other=0)
    v=tl.load(V+src,valid[:,None],other=0)
    if HEAD_MAJOR:
        rb=r//W
        p=r%W
        dst=((rb[:,None]*2+c[None,:]//64)*W+p[:,None])*64+c[None,:]%64
    else:
        dst=r[:,None]*128+c[None,:]
    tl.store(OK+dst,k,r[:,None]<N)
    tl.store(OV+dst,v,r[:,None]<N)


def _check_cache(k,v,slots,rows,width):
    if (not 1<=rows<=32 or not 1<=width<=2048 or rows*width>65536
            or k.ndim!=3 or k.shape[1:]!=(2,64) or k.shape!=v.shape
            or not k.is_cuda or k.dtype!=torch.float16 or v.dtype!=torch.float16
            or k.device!=v.device or not k.is_contiguous() or not v.is_contiguous()
            or not slots.is_contiguous() or slots.ndim!=1 or slots.numel()!=rows*width
            or slots.dtype!=torch.long or slots.device!=k.device or k.shape[0]<=0):
        raise ValueError("Expected contiguous SM86 FP16 [slots,2,64] cache and int64 slot metadata")


def gather_pair(k,v,slots,rows,width,*,block_rows=8,head_major=False):
    """Return (K,V) in [rows,2,width,64] logical layout.

    Input slots must be valid physical indices, including duplicated padding.
    No host reads/synchronization, graph-capture safe.
    """
    _check_cache(k,v,slots,rows,width)
    if block_rows not in (4,8,16,32):
        raise ValueError("Unsupported row tile")
    if torch.is_grad_enabled() and (k.requires_grad or v.requires_grad):
        raise RuntimeError("Inference only")
    shape=(rows,2,width,64) if head_major else (rows,width,2,64)
    out_k=torch.empty(shape,device=k.device,dtype=k.dtype)
    out_v=torch.empty_like(out_k)
    _gather_pair[(triton.cdiv(rows*width,block_rows),)](
        k,v,slots,out_k,out_v,rows*width,width,k.shape[0],
        block_rows,head_major,num_warps=4)
    if head_major:
        return out_k,out_v
    return out_k.permute(0,2,1,3),out_v.permute(0,2,1,3)


@triton.jit
def _direct_gqa(Q,K,V,S,M,Y,B:tl.constexpr,W:tl.constexpr,CAP:tl.constexpr,
                QH:tl.constexpr,QR:tl.constexpr,QD:tl.constexpr,T:tl.constexpr):
    r=tl.program_id(0)
    h=tl.program_id(1)
    g=tl.arange(0,16)
    d=tl.arange(0,64)
    j=tl.arange(0,T)
    active=tl.load(M+r*W+j,j<W,other=False)
    slot=tl.load(S+r*W+j,j<W,other=0)
    safe=active&(slot>=0)&(slot<CAP)
    q=tl.load(Q+(h*7+g[:,None])*QH+r*QR+d[None,:]*QD,
              g[:,None]<7,other=0)
    k=tl.load(K+slot[None,:]*128+h*64+d[:,None],safe[None,:],other=0)
    score=tl.dot(q,k,out_dtype=tl.float32)
    # PyTorch legacy path rounds the GEMM output to FP16, divides by
    # sqrt(64), then rounds scores to FP16 before FP32 softmax.
    score=(score.to(tl.float16).to(tl.float32)*0.125).to(tl.float16).to(tl.float32)
    score=tl.where(active[None,:],score,-float("inf"))
    p=tl.exp(score-tl.max(score,axis=1)[:,None])
    p=(p/tl.sum(p,axis=1)[:,None]).to(tl.float16)
    v=tl.load(V+slot[:,None]*128+h*64+d[None,:],safe[:,None],other=0)
    out=tl.dot(p,v,out_dtype=tl.float32)
    tl.store(Y+((h*7+g[:,None])*B+r)*64+d[None,:],out.to(tl.float16),
             g[:,None]<7)


def direct_gqa(q,k,v,slots,valid,*,warps=4,return_kernel=False):
    """Experimental direct FP16 GQA, [1,14,B,64], context width <=512.

    Every row must contain at least one valid token. Padded tokens must
    have finite valid-cache substitutes in the reference implementation.
    Metadata is trusted scheduler input. This is not online softmax or
    long-context FlashAttention; one CTA handles each request/KV head.
    """
    if valid.ndim!=2:
        raise ValueError("Expected two-dimensional mask")
    rows,width=valid.shape
    _check_cache(k,v,slots,rows,width)
    if (q.shape!=(1,14,rows,64) or q.device!=k.device or q.dtype!=torch.float16
            or valid.device!=k.device or valid.dtype!=torch.bool or not valid.is_contiguous()
            or not 1<=width<=512 or warps not in (4,8)):
        raise ValueError("Unsupported direct GQA geometry")
    if torch.is_grad_enabled() and (q.requires_grad or k.requires_grad or v.requires_grad):
        raise RuntimeError("Inference only")
    out=torch.empty((1,14,rows,64),device=q.device,dtype=q.dtype)
    handle=_direct_gqa[(rows,2)](q,k,v,slots,valid,out,rows,width,k.shape[0],
        q.stride(1),q.stride(2),q.stride(3),max(16,triton.next_power_of_2(width)),
        num_warps=warps)
    return (out,handle) if return_kernel else out
