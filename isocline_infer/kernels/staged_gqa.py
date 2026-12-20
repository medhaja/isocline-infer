"""Experimental split direct GQA stages for numerical isolation.

Direct score and value stages use FP16 tensor core dot products. Preserve
legacy FP16 score rounding, use PyTorch FP32 softmax between the stages,
and allow either stage to be replaced independently with the reference.
Only trusted scheduler-owned metadata; not enabled in serving.
"""
import torch
import triton
import triton.language as tl
from isocline_infer.kernels.paired_kv_gather import _check_cache


@triton.jit
def _gather_one(X,S,Y,N:tl.constexpr,W:tl.constexpr,CAP:tl.constexpr,BR:tl.constexpr):
    r=tl.program_id(0)*BR+tl.arange(0,BR)
    c=tl.arange(0,128)
    slot=tl.load(S+r,r<N,other=0)
    ok=(r<N)&(slot>=0)&(slot<CAP)
    x=tl.load(X+slot[:,None]*128+c[None,:],ok[:,None],other=0)
    dst=((r[:,None]//W*2+c[None,:]//64)*W+r[:,None]%W)*64+c[None,:]%64
    tl.store(Y+dst,x,r[:,None]<N)


@triton.jit
def _score(Q,K,S,M,O,B:tl.constexpr,W:tl.constexpr,CAP:tl.constexpr,
           QH:tl.constexpr,QR:tl.constexpr,QD:tl.constexpr,T:tl.constexpr):
    r=tl.program_id(0)
    h=tl.program_id(1)
    g=tl.arange(0,16)
    d=tl.arange(0,64)
    j=tl.arange(0,T)
    active=tl.load(M+r*W+j,j<W,other=False)
    slot=tl.load(S+r*W+j,j<W,other=0)
    safe=active&(slot>=0)&(slot<CAP)
    q=tl.load(Q+(h*7+g[:,None])*QH+r*QR+d[None,:]*QD,g[:,None]<7,other=0)
    k=tl.load(K+slot[None,:]*128+h*64+d[:,None],safe[None,:],other=0)
    x=tl.dot(q,k,out_dtype=tl.float32)
    x=(x.to(tl.float16).to(tl.float32)*0.125).to(tl.float16)
    x=tl.where(active[None,:],x,-float("inf"))
    tl.store(O+((r*2+h)*7+g[:,None])*W+j[None,:],x,(g[:,None]<7)&(j[None,:]<W))


@triton.jit
def _value(P,V,S,M,Y,B:tl.constexpr,W:tl.constexpr,CAP:tl.constexpr,T:tl.constexpr):
    r=tl.program_id(0)
    h=tl.program_id(1)
    g=tl.arange(0,16)
    d=tl.arange(0,64)
    j=tl.arange(0,T)
    active=tl.load(M+r*W+j,j<W,other=False)
    slot=tl.load(S+r*W+j,j<W,other=0)
    safe=active&(slot>=0)&(slot<CAP)
    p=tl.load(P+((r*2+h)*7+g[:,None])*W+j[None,:],
              (g[:,None]<7)&(j[None,:]<W),other=0)
    v=tl.load(V+slot[:,None]*128+h*64+d[None,:],safe[:,None],other=0)
    out=tl.dot(p,v,out_dtype=tl.float32)
    tl.store(Y+((h*7+g[:,None])*B+r)*64+d[None,:],out.to(tl.float16),g[:,None]<7)


def _metadata(x,slots,valid,warps):
    if valid.ndim!=2:
        raise ValueError("Expected [batch,width] valid mask")
    b,w=valid.shape
    _check_cache(x,x,slots,b,w)
    if not 1<=w<=512 or warps not in (4,8) or valid.device!=x.device or valid.dtype!=torch.bool or not valid.is_contiguous():
        raise ValueError("Unsupported staged GQA geometry")
    return b,w


def gather_one(x,slots,b,w,*,block_rows=16):
    _check_cache(x,x,slots,b,w)
    if block_rows not in (4,8,16,32):
        raise ValueError("Invalid gather tile")
    if torch.is_grad_enabled() and x.requires_grad:
        raise RuntimeError("Inference only")
    out=torch.empty((b,2,w,64),device=x.device,dtype=x.dtype)
    _gather_one[(triton.cdiv(b*w,block_rows),)](x,slots,out,b*w,w,x.shape[0],block_rows,num_warps=4)
    return out


def direct_scores(q,k,slots,valid,*,warps=4):
    b,w=_metadata(k,slots,valid,warps)
    if q.shape!=(1,14,b,64) or q.device!=k.device or q.dtype!=k.dtype:
        raise ValueError("Expected FP16 Qwen D64 query")
    if torch.is_grad_enabled() and (q.requires_grad or k.requires_grad):
        raise RuntimeError("Inference only")
    y=torch.empty((b,2,7,1,w),device=q.device,dtype=q.dtype)
    _score[(b,2)](q,k,slots,valid,y,b,w,k.shape[0],q.stride(1),q.stride(2),q.stride(3),
                    max(16,triton.next_power_of_2(w)),num_warps=warps)
    return y


def direct_values(probs,v,slots,valid,*,warps=4):
    b,w=_metadata(v,slots,valid,warps)
    if (probs.shape!=(b,2,7,1,w) or probs.dtype!=v.dtype or probs.device!=v.device
            or not probs.is_contiguous()):
        raise ValueError("Expected contiguous FP16 legacy attention probabilities")
    if torch.is_grad_enabled() and (probs.requires_grad or v.requires_grad):
        raise RuntimeError("Inference only")
    out=torch.empty((1,14,b,64),device=v.device,dtype=v.dtype)
    _value[(b,2)](probs,v,slots,valid,out,b,w,v.shape[0],
                    max(16,triton.next_power_of_2(w)),num_warps=warps)
    return out


def torch_scores(q,k,valid):
    b,w=valid.shape
    queries=q.permute(2,1,0,3).reshape(b,2,7,1,64)
    scores=torch.einsum("bhgtd,bhsd->bhgts",queries,k)/8.0
    return scores.masked_fill(~valid[:,None,None,None,:],float("-inf"))


def torch_probs(scores):
    return torch.softmax(scores.float(),dim=-1).to(scores.dtype)


def torch_values(probs,v):
    b=probs.shape[0]
    return torch.einsum("bhgts,bhsd->bhgtd",probs,v).reshape(b,14,1,64).permute(2,1,0,3)


def staged_gqa(q,k,v,slots,valid,*,warps=4):
    return direct_values(torch_probs(direct_scores(q,k,slots,valid,warps=warps)),v,slots,valid,warps=warps)


def score_direct(q,k,v,slots,valid,*,warps=4,block_rows=16):
    b,w=valid.shape
    p=torch_probs(direct_scores(q,k,slots,valid,warps=warps))
    return torch_values(p,gather_one(v,slots,b,w,block_rows=block_rows))


def value_direct(q,k,v,slots,valid,*,warps=4,block_rows=16):
    b,w=valid.shape
    p=torch_probs(torch_scores(q,gather_one(k,slots,b,w,block_rows=block_rows),valid))
    return direct_values(p,v,slots,valid,warps=warps)
