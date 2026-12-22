"""Experimental K-group W8A8 tensor-core MLP projections on SM86.

Independent signed INT8 scales per (row, K group); integer dot products
reset at group boundaries and dequantize into FP32 accumulators. Optional
one-sided second digit reduces activation or weight rounding error without
three dot products per group. Fused gate/up preserves FP16 SwiGLU stages.
"""
import torch
import triton
import triton.language as tl

GROUPS=(32,64,128,256)
MODES={"plain":0,"activation":1,"weight":2}
TILES=((32,64,4,3),(64,64,4,3),(64,128,8,2))
RATIO=254


@triton.jit
def _round(v):
    f=tl.floor(v)
    d=v-f
    add=(d>.5)|((d==.5)&((f.to(tl.int32)&1)!=0))
    return tl.minimum(tl.maximum(f+add.to(tl.float32),-127.),127.).to(tl.int8)


@triton.jit
def _group_quant(X,Q,R,S,SCALE,M:tl.constexpr,K:tl.constexpr,G:tl.constexpr,
                 SMOOTH:tl.constexpr,RESIDUAL:tl.constexpr):
    row=tl.program_id(0);group=tl.program_id(1)
    k=group*G+tl.arange(0,G)
    x=tl.load(X+row*K+k,k<K,other=0).to(tl.float32)
    if SMOOTH:
        x=x*tl.load(SCALE+k,k<K,other=1.)
    mx=tl.max(tl.abs(x),axis=0)
    scale=tl.where(mx==0,1.,tl.div_rn(mx,127.))
    v=tl.div_rn(x,scale)
    q=_round(v)
    tl.store(Q+row*K+k,q,k<K)
    if RESIDUAL:
        r=_round((v-q.to(tl.float32))*254.)
        tl.store(R+row*K+k,r,k<K)
    # Group-major scale storage: adjacent output lanes read adjacent scales.
    tl.store(S+group*M+row,scale)


def quantize(x,group,scale=None,*,residual=False):
    if (group not in GROUPS or x.ndim not in (2,3) or not x.is_cuda
            or x.dtype!=torch.float16 or not x.is_contiguous() or not x.numel()
            or not 1<=x.shape[-1]<=4864 or torch.is_grad_enabled()
            or torch.cuda.get_device_capability(x.device)!=(8,6)):
        raise ValueError("Unsupported grouped quantization input")
    k=x.shape[-1];m=x.numel()//k
    if not 1<=m<=9728:
        raise ValueError("Invalid grouped quantization rows")
    if scale is not None and (scale.shape!=(k,) or scale.dtype!=torch.float32
            or scale.device!=x.device or not scale.is_contiguous()):
        raise ValueError("Invalid smoothing vector")
    q=torch.empty((m,k),device=x.device,dtype=torch.int8)
    r=torch.empty_like(q) if residual else q
    s=torch.empty((triton.cdiv(k,group),m),device=x.device,dtype=torch.float32)
    _group_quant[(m,triton.cdiv(k,group))](x,q,r,s,scale if scale is not None else s,
                       m,k,group,scale is not None,residual,
                       num_warps=1 if group<=64 else 4,enable_fp_fusion=False)
    return q,r,s


@torch.no_grad()
def prepare_weight(w,group,scale=None,*,residual=False):
    if w.ndim!=2:
        raise ValueError("Expected output-row weight matrix")
    if scale is not None and not bool((torch.isfinite(scale)&(scale>0)).all()):
        raise ValueError("Smoothing scale must be finite and positive")
    return quantize(w,group,scale,residual=residual)


@triton.jit
def _group_dot(A,AR,W,WR,AS,WS,Y,M:tl.constexpr,N:tl.constexpr,K:tl.constexpr,
               G:tl.constexpr,BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr,
               MODE:tl.constexpr,GATE:tl.constexpr):
    # Group the launch order across M to encourage reuse of cached weights.
    pm=tl.cdiv(M,BM);pn=tl.cdiv(N,BN)
    pid=tl.program_id(0)
    block=8*pn;start=(pid//block)*8
    actual=tl.minimum(pm-start,8)
    im=start+(pid%block)%actual
    jn=(pid%block)//actual
    m=im*BM+tl.arange(0,BM)
    n=jn*BN+tl.arange(0,BN)
    kk=tl.arange(0,BK)
    out=tl.full((BM,BN),0,tl.float32)
    out_u=tl.full((BM,BN),0,tl.float32)
    for g in range(tl.cdiv(K,G)):
        ag=tl.full((BM,BN),0,tl.int32)
        au=tl.full((BM,BN),0,tl.int32)
        cg=tl.full((BM,BN),0,tl.int32)
        cu=tl.full((BM,BN),0,tl.int32)
        for j in tl.static_range(G//BK):
            k=g*G+j*BK+kk
            ma=(m[:,None]<M)&(k[None,:]<K)
            mw=(k[:,None]<K)&(n[None,:]<N)
            a=tl.load(A+m[:,None]*K+k[None,:],ma,other=0)
            w=tl.load(W+n[None,:]*K+k[:,None],mw,other=0)
            ag=tl.dot(a,w,ag)
            if MODE==1:
                ar=tl.load(AR+m[:,None]*K+k[None,:],ma,other=0)
                cg=tl.dot(ar,w,cg)
            elif MODE==2:
                wr=tl.load(WR+n[None,:]*K+k[:,None],mw,other=0)
                cg=tl.dot(a,wr,cg)
            if GATE:
                u=tl.load(W+(N+n[None,:])*K+k[:,None],mw,other=0)
                au=tl.dot(a,u,au)
                if MODE==1:
                    cu=tl.dot(ar,u,cu)
                elif MODE==2:
                    ur=tl.load(WR+(N+n[None,:])*K+k[:,None],mw,other=0)
                    cu=tl.dot(a,ur,cu)
        sa=tl.load(AS+g*M+m,m<M,other=0)
        if GATE:
            sw=tl.load(WS+g*(2*N)+n,n<N,other=0)
            su=tl.load(WS+g*(2*N)+N+n,n<N,other=0)
        else:
            sw=tl.load(WS+g*N+n,n<N,other=0)
        v=ag.to(tl.float32)
        if MODE!=0:
            v=v+cg.to(tl.float32)*(1./254.)
        out=out+v*sa[:,None]*sw[None,:]
        if GATE:
            u=au.to(tl.float32)
            if MODE!=0:
                u=u+cu.to(tl.float32)*(1./254.)
            out_u=out_u+u*sa[:,None]*su[None,:]
    if GATE:
        g=out.to(tl.float16).to(tl.float32)
        u=out_u.to(tl.float16).to(tl.float32)
        silu=tl.div_rn(g,1.+tl.exp(-g)).to(tl.float16).to(tl.float32)
        out=silu*u
    tl.store(Y+m[:,None]*N+n[None,:],out.to(tl.float16),
             (m[:,None]<M)&(n[None,:]<N))


def grouped(x,prepared,group,*,inverse_scale=None,mode="plain",gate=False,
            tile=TILES[0],return_kernel=False):
    q,r,s=prepared
    if (group not in GROUPS or mode not in MODES or tile not in TILES
            or torch.is_grad_enabled() or x.ndim not in (2,3)
            or not x.is_cuda or x.dtype!=torch.float16 or not x.is_contiguous()
            or not x.numel() or q.ndim!=2 or q.shape!=r.shape or q.dtype!=torch.int8
            or r.dtype!=q.dtype or not q.is_contiguous() or not r.is_contiguous()
            or q.shape[1]!=x.shape[-1] or not 1<=q.shape[1]<=4864
            or not 1<=q.shape[0]<=9728 or (gate and q.shape[0]%2)
            or s.dtype!=torch.float32 or not s.is_contiguous()
            or s.shape!=(triton.cdiv(q.shape[1],group),q.shape[0])
            or any(t.device!=x.device for t in prepared)
            or (mode=="weight" and q.data_ptr()==r.data_ptr())
            or torch.cuda.get_device_capability(x.device)!=(8,6)):
        raise ValueError("Unsupported grouped W8A8 geometry/state")
    k=q.shape[1];m=x.numel()//k
    if not 1<=m<=512:
        raise ValueError("Unsupported grouped W8A8 rows")
    a,ar,sa=quantize(x,group,inverse_scale,residual=mode=="activation")
    n=q.shape[0]//2 if gate else q.shape[0]
    bm,bn,warps,stages=tile
    y=torch.empty((m,n),device=x.device,dtype=torch.float16)
    h=_group_dot[(triton.cdiv(m,bm)*triton.cdiv(n,bn),)](
        a,ar,q,r,sa,s,y,m,n,k,group,bm,bn,min(group,64),MODES[mode],gate,
        num_warps=warps,num_stages=stages)
    out=y.reshape(*x.shape[:-1],n)
    return (out,h) if return_kernel else out
