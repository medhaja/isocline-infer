"""Experimental SM86 FP16 MLP kernels, no model dispatch.

Fused gate/up holds both FP32 accumulators, rounds each projection to FP16,
then computes SwiGLU without writing the two expansion matrices. Split-K
down projection accumulates partial FP32 tiles and reduces once to FP16.
Floating reduction/exp order can differ from cuBLAS/native SwiGLU.
"""
import torch
import triton
import triton.language as tl

GATE_TILES=((32,64,32,4,3),(32,128,32,4,3),(64,64,32,4,3),
            (64,128,32,8,3),(32,64,64,4,2),(64,64,64,8,2))
# tile M,N,K, warps, stages, splits
DOWN_TILES=((32,64,64,4,3,2),(32,64,64,4,3,4),
            (64,64,32,4,3,2),(64,64,32,4,3,4),
            (32,128,64,4,3,4),(32,64,64,4,3,8))


@triton.jit
def _fused_gate(X,W,Y,M:tl.constexpr,K:tl.constexpr,I:tl.constexpr,
                BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr):
    rm=tl.program_id(0)*BM+tl.arange(0,BM)
    rn=tl.program_id(1)*BN+tl.arange(0,BN)
    rk=tl.arange(0,BK)
    ag=tl.full((BM,BN),0,tl.float32)
    au=tl.full((BM,BN),0,tl.float32)
    for step in range(triton.cdiv(K,BK)):
        k=step*BK+rk
        a=tl.load(X+rm[:,None]*K+k[None,:],(rm[:,None]<M)&(k[None,:]<K),other=0)
        g=tl.load(W+rn[None,:]*K+k[:,None],(rn[None,:]<I)&(k[:,None]<K),other=0)
        u=tl.load(W+(rn[None,:]+I)*K+k[:,None],(rn[None,:]<I)&(k[:,None]<K),other=0)
        ag=tl.dot(a,g,ag)
        au=tl.dot(a,u,au)
    g=ag.to(tl.float16).to(tl.float32)
    u=au.to(tl.float16).to(tl.float32)
    silu=tl.div_rn(g,1.0+tl.exp(-g)).to(tl.float16).to(tl.float32)
    tl.store(Y+rm[:,None]*I+rn[None,:],(silu*u).to(tl.float16),
             (rm[:,None]<M)&(rn[None,:]<I))


@triton.jit
def _down_partial(X,W,P,M:tl.constexpr,N:tl.constexpr,K:tl.constexpr,
                  BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr,S:tl.constexpr):
    rm=tl.program_id(0)*BM+tl.arange(0,BM)
    rn=tl.program_id(1)*BN+tl.arange(0,BN)
    split=tl.program_id(2)
    rk=tl.arange(0,BK)
    # Contiguous, nonoverlapping contraction partitions. A partial last
    # tile is masked; no atomic adds or FP16 partial storage.
    steps=triton.cdiv(K,S*BK)
    acc=tl.full((BM,BN),0,tl.float32)
    for i in range(steps):
        k=(split*steps+i)*BK+rk
        a=tl.load(X+rm[:,None]*K+k[None,:],(rm[:,None]<M)&(k[None,:]<K),other=0)
        w=tl.load(W+rn[None,:]*K+k[:,None],(rn[None,:]<N)&(k[:,None]<K),other=0)
        acc=tl.dot(a,w,acc)
    tl.store(P+split*M*N+rm[:,None]*N+rn[None,:],acc,
             (rm[:,None]<M)&(rn[None,:]<N))


@triton.jit
def _down_reduce(P,Y,L:tl.constexpr,S:tl.constexpr,T:tl.constexpr):
    i=tl.program_id(0)*T+tl.arange(0,T)
    s=tl.arange(0,S)
    p=tl.load(P+s[:,None]*L+i[None,:],i[None,:]<L,other=0)
    y=tl.sum(p,axis=0)
    tl.store(Y+i,y.to(tl.float16),i<L)


def _check(x,w):
    if (x.ndim not in (2,3) or w.ndim!=2 or x.shape[-1]!=w.shape[1]
            or not x.is_cuda or x.dtype!=torch.float16 or w.dtype!=x.dtype or w.device!=x.device
            or not x.is_contiguous() or not w.is_contiguous() or torch.is_grad_enabled()
            or torch.cuda.get_device_capability(x.device)!=(8,6)):
        raise ValueError("Expected contiguous frozen FP16 SM86 inference inputs")
    m=x.numel()//x.shape[-1] if x.shape[-1] else 0
    if not 1<=m<=256 or not 1<=w.shape[1]<=4864 or not 1<=w.shape[0]<=9728:
        raise ValueError("Unsupported FP16 MLP dimensions")
    return m,w.shape[0],w.shape[1]


def fused_gate_up(x,weight,*,tile=GATE_TILES[0],return_kernel=False):
    m,n,k=_check(x,weight)
    if n%2 or tile not in GATE_TILES:
        raise ValueError("Unsupported gate/up shape or tile")
    i=n//2
    bm,bn,bk,warps,stages=tile
    out=torch.empty((m,i),device=x.device,dtype=x.dtype)
    h=_fused_gate[(triton.cdiv(m,bm),triton.cdiv(i,bn))](
        x,weight,out,m,k,i,bm,bn,bk,num_warps=warps,num_stages=stages)
    out=out.reshape(*x.shape[:-1],i)
    return (out,h) if return_kernel else out


def splitk_down(x,weight,*,tile=DOWN_TILES[0],return_kernel=False):
    m,n,k=_check(x,weight)
    if tile not in DOWN_TILES:
        raise ValueError("Unsupported down tile")
    bm,bn,bk,warps,stages,s=tile
    part=torch.empty((s,m,n),device=x.device,dtype=torch.float32)
    out=torch.empty((m,n),device=x.device,dtype=x.dtype)
    h=_down_partial[(triton.cdiv(m,bm),triton.cdiv(n,bn),s)](
        x,weight,part,m,n,k,bm,bn,bk,s,num_warps=warps,num_stages=stages)
    _down_reduce[(triton.cdiv(m*n,256),)](part,out,m*n,s,256,num_warps=4)
    out=out.reshape(*x.shape[:-1],n)
    return (out,h) if return_kernel else out
