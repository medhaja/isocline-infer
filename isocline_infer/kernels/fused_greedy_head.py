"""Experimental finite-FP16 greedy vocabulary projection, SM86 only.

Fuse FP16-rounded GEMM scores with per-tile winner extraction. Only tile
winners are materialized, then a second kernel resolves global ties by
lowest vocabulary index. No serving dispatch. Numerical equality to
cuBLAS is not guaranteed: each tile must qualify on real activations.
"""
import torch
import triton
import triton.language as tl


# (rows, vocabulary tile, contraction tile, warps, stages)
TILES = ((16,128,32,4,3),(32,128,32,4,3),(32,128,64,4,3),
         (32,256,32,8,3),(64,128,32,4,3),(64,256,32,8,3),
         (64,128,64,8,2))
ARGMAX_TILES = (1024,2048,4096)


@triton.jit
def _project(X,W,PART,IDS,M:tl.constexpr,N:tl.constexpr,K:tl.constexpr,
             NT:tl.constexpr,BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr):
    # Adjacent CTAs for the same vocabulary tile reuse the weight panel.
    pm=tl.program_id(0)
    pn=tl.program_id(1)
    rm=pm*BM+tl.arange(0,BM)
    rn=pn*BN+tl.arange(0,BN)
    rk=tl.arange(0,BK)
    acc=tl.full((BM,BN),0,tl.float32)
    for step in range(triton.cdiv(K,BK)):
        kk=step*BK+rk
        a=tl.load(X+rm[:,None]*K+kk[None,:],(rm[:,None]<M)&(kk[None,:]<K),other=0)
        b=tl.load(W+rn[None,:]*K+kk[:,None],(rn[None,:]<N)&(kk[:,None]<K),other=0)
        acc=tl.dot(a,b,acc)
    # PyTorch greedy compares actual FP16 logits, not the FP32 accumulator.
    score=acc.to(tl.float16).to(tl.float32)
    score=tl.where(rn[None,:]<N,score,-float("inf"))
    best=tl.max(score,axis=1)
    idx=tl.min(tl.where((score==best[:,None])&(rn[None,:]<N),rn[None,:],N),axis=1)
    tl.store(PART+rm*NT+pn,best.to(tl.float16),rm<M)
    tl.store(IDS+rm*NT+pn,idx,rm<M)


@triton.jit
def _tile_argmax(X,PART,IDS,N:tl.constexpr,NT:tl.constexpr,BN:tl.constexpr):
    r=tl.program_id(0)
    p=tl.program_id(1)
    j=p*BN+tl.arange(0,BN)
    x=tl.load(X+r*N+j,j<N,other=-float("inf")).to(tl.float32)
    best=tl.max(x,axis=0)
    idx=tl.min(tl.where((x==best)&(j<N),j,N),axis=0)
    tl.store(PART+r*NT+p,best.to(tl.float16))
    tl.store(IDS+r*NT+p,idx)


@triton.jit
def _finish(PART,IDS,OUT,SCORES,N:tl.constexpr,NT:tl.constexpr,T:tl.constexpr):
    r=tl.program_id(0)
    j=tl.arange(0,T)
    val=tl.load(PART+r*NT+j,j<NT,other=-float("inf")).to(tl.float32)
    idx=tl.load(IDS+r*NT+j,j<NT,other=N)
    best=tl.max(val,axis=0)
    token=tl.min(tl.where(val==best,idx,N),axis=0)
    tl.store(OUT+r,token.to(tl.int64))
    tl.store(SCORES+r,best.to(tl.float16))


def _check(x):
    if (x.ndim!=2 or not x.is_cuda or x.dtype!=torch.float16
            or not x.is_contiguous() or not 1<=x.shape[0]<=256
            or x.shape[1]<=0 or torch.is_grad_enabled()
            or torch.cuda.get_device_capability(x.device)!=(8,6)):
        raise ValueError("Expected contiguous finite FP16 SM86 inference matrix")


def _buffers(x,m,n,nt):
    if nt>8192 or not 1<=n<=262144:
        raise ValueError("Unsupported vocabulary tile count")
    part=torch.empty((m,nt),device=x.device,dtype=torch.float16)
    ids=torch.empty((m,nt),device=x.device,dtype=torch.int32)
    out=torch.empty((m,),device=x.device,dtype=torch.long)
    scores=torch.empty((m,),device=x.device,dtype=torch.float16)
    return part,ids,out,scores


def fused_greedy_head(x,weight,*,tile=TILES[1],return_kernel=False):
    """Return (greedy token IDs, winning FP16 scores); finite logits only."""
    _check(x)
    m,k=x.shape
    if (weight.ndim!=2 or weight.shape[1]!=k or weight.shape[0]<=0
            or weight.dtype!=x.dtype or weight.device!=x.device
            or not weight.is_contiguous() or tile not in TILES or k>4096):
        raise ValueError("Unsupported greedy projection geometry")
    n=weight.shape[0]
    bm,bn,bk,warps,stages=tile
    nt=triton.cdiv(n,bn)
    part,ids,out,scores=_buffers(x,m,n,nt)
    compiled=_project[(triton.cdiv(m,bm),nt)](x,weight,part,ids,m,n,k,nt,bm,bn,bk,
                                            num_warps=warps,num_stages=stages)
    _finish[(m,)](part,ids,out,scores,n,nt,triton.next_power_of_2(nt),num_warps=4)
    return (out,scores,compiled) if return_kernel else (out,scores)


def tiled_argmax(logits,*,tile=2048):
    """Finite FP16 logits; exact first-index tie policy."""
    _check(logits)
    if tile not in ARGMAX_TILES:
        raise ValueError("Unsupported argmax tile")
    m,n=logits.shape
    nt=triton.cdiv(n,tile)
    part,ids,out,scores=_buffers(logits,m,n,nt)
    _tile_argmax[(m,nt)](logits,part,ids,n,nt,tile,num_warps=4)
    _finish[(m,)](part,ids,out,scores,n,nt,triton.next_power_of_2(nt),num_warps=4)
    return out,scores
