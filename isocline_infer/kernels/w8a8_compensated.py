"""Two-digit signed INT8 compensation on SM86, experimental inference only.

For v=x/scale, q=round(v), r=round(254*(v-q)). The reconstruction is
scale*(q+r/254). A and W corrections share one signed INT32 accumulator:
qA*qW + (rA*qW + qA*rW)/254. The second-order residual product is omitted.
The variants isolate activation error, weight error and both corrections.
"""
import torch
import triton
import triton.language as tl

RATIO=254
MODES={"activation":1,"weight":2,"both":3}
TILES=((32,64,64,4,3),(64,64,64,4,3),(32,128,64,4,2),
       (64,64,64,8,2),(32,64,128,4,2))


@triton.jit
def _rne(v):
    f=tl.floor(v)
    frac=v-f
    plus=(frac>0.5)|((frac==0.5)&((f.to(tl.int32)&1)!=0))
    return tl.minimum(tl.maximum(f+plus.to(tl.float32),-127.0),127.0).to(tl.int8)


@triton.jit
def _digits(X,Q,R,S,INV,K:tl.constexpr,B:tl.constexpr,SMOOTH:tl.constexpr,
            RESIDUAL:tl.constexpr):
    m=tl.program_id(0)
    k=tl.arange(0,B)
    x=tl.load(X+m*K+k,k<K,other=0).to(tl.float32)
    if SMOOTH:
        x=x*tl.load(INV+k,k<K,other=1.0)
    maximum=tl.max(tl.abs(x),axis=0)
    scale=tl.where(maximum==0,1.0,tl.div_rn(maximum,127.0))
    v=tl.div_rn(x,scale)
    q=_rne(v)
    tl.store(Q+m*K+k,q,k<K)
    if RESIDUAL:
        r=_rne((v-q.to(tl.float32))*254.0)
        tl.store(R+m*K+k,r,k<K)
    tl.store(S+m,scale)


def activation_digits(x,inverse_scale=None,*,residual=True):
    if (not x.is_cuda or x.dtype!=torch.float16 or not x.is_contiguous()
            or x.ndim not in (2,3) or not 1<=x.shape[-1]<=4864 or x.numel()==0):
        raise ValueError("Expected contiguous CUDA FP16 activations")
    k=x.shape[-1];m=x.numel()//k
    if inverse_scale is not None and (inverse_scale.shape!=(k,) or inverse_scale.dtype!=torch.float32
            or inverse_scale.device!=x.device or not inverse_scale.is_contiguous()):
        raise ValueError("Invalid inverse scale")
    q=torch.empty((m,k),device=x.device,dtype=torch.int8)
    r=torch.empty_like(q) if residual else q
    s=torch.empty((m,),device=x.device,dtype=torch.float32)
    b=triton.next_power_of_2(k)
    _digits[(m,)](x,q,r,s,inverse_scale if inverse_scale is not None else s,k,b,
                  inverse_scale is not None,residual,num_warps=4 if b<=4096 else 8,
                  enable_fp_fusion=False)
    return q,r,s


@torch.no_grad()
def weight_digits(weight,input_scale=None,chunk_rows=1024):
    if (weight.ndim!=2 or not weight.is_cuda or weight.dtype!=torch.float16
            or not weight.is_contiguous() or not 1<=weight.shape[1]<=4864
            or weight.shape[0]<1 or chunk_rows<1):
        raise ValueError("Expected contiguous CUDA FP16 weights")
    n,k=weight.shape
    if input_scale is not None and (input_scale.shape!=(k,) or input_scale.dtype!=torch.float32
            or input_scale.device!=weight.device or not bool((torch.isfinite(input_scale)&(input_scale>0)).all())):
        raise ValueError("Invalid smoothing scale")
    q=torch.empty((n,k),device=weight.device,dtype=torch.int8)
    r=torch.empty_like(q)
    s=torch.empty(n,device=weight.device,dtype=torch.float32)
    for start in range(0,n,chunk_rows):
        end=min(n,start+chunk_rows)
        w=weight[start:end].float()
        if input_scale is not None:
            w=w*input_scale
        maxval=w.abs().amax(dim=1)
        scale=torch.where(maxval==0,1.0,maxval/127.0)
        v=w/scale[:,None]
        hi=v.round().clamp(-127,127)
        lo=((v-hi)*RATIO).round().clamp(-127,127)
        q[start:end].copy_(hi.to(torch.int8))
        r[start:end].copy_(lo.to(torch.int8))
        s[start:end].copy_(scale)
    return q,r,s


@triton.jit
def _dot_pair(A,R,W,V,AS,WS,Y,M:tl.constexpr,N:tl.constexpr,K:tl.constexpr,
              BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr,MODE:tl.constexpr,
              GATE:tl.constexpr):
    # N is the logical output width: for GATE, W has twice that many rows.
    pm=tl.cdiv(M,BM)
    pn=tl.cdiv(N,BN)
    pid=tl.program_id(0)
    # Group by up to 8 tiles in M, sharing weight cache lines across CTAs.
    size=8*pn
    group=pid//size
    start=group*8
    actual=tl.minimum(pm-start,8)
    rm=(start+(pid%size)%actual)*BM+tl.arange(0,BM)
    rn=((pid%size)//actual)*BN+tl.arange(0,BN)
    rk=tl.arange(0,BK)
    main=tl.full((BM,BN),0,tl.int32)
    corr=tl.full((BM,BN),0,tl.int32)
    main_u=tl.full((BM,BN),0,tl.int32)
    corr_u=tl.full((BM,BN),0,tl.int32)
    for step in range(tl.cdiv(K,BK)):
        k=step*BK+rk
        ma=(rm[:,None]<M)&(k[None,:]<K)
        mw=(k[:,None]<K)&(rn[None,:]<N)
        a=tl.load(A+rm[:,None]*K+k[None,:],ma,other=0)
        w=tl.load(W+rn[None,:]*K+k[:,None],mw,other=0)
        main=tl.dot(a,w,main)
        if MODE&1:
            ar=tl.load(R+rm[:,None]*K+k[None,:],ma,other=0)
            corr=tl.dot(ar,w,corr)
        if MODE&2:
            wr=tl.load(V+rn[None,:]*K+k[:,None],mw,other=0)
            corr=tl.dot(a,wr,corr)
        if GATE:
            u=tl.load(W+(rn[None,:]+N)*K+k[:,None],mw,other=0)
            main_u=tl.dot(a,u,main_u)
            if MODE&1:
                corr_u=tl.dot(ar,u,corr_u)
            if MODE&2:
                ur=tl.load(V+(rn[None,:]+N)*K+k[:,None],mw,other=0)
                corr_u=tl.dot(a,ur,corr_u)
    sa=tl.load(AS+rm,rm<M,other=0)
    sw=tl.load(WS+rn,rn<N,other=0)
    val=(main.to(tl.float32)+corr.to(tl.float32)*(1.0/254.0))*sa[:,None]*sw[None,:]
    if GATE:
        su=tl.load(WS+N+rn,rn<N,other=0)
        g=val.to(tl.float16).to(tl.float32)
        u=((main_u.to(tl.float32)+corr_u.to(tl.float32)*(1.0/254.0))*sa[:,None]*su[None,:]).to(tl.float16).to(tl.float32)
        silu=tl.div_rn(g,1.0+tl.exp(-g)).to(tl.float16).to(tl.float32)
        val=silu*u
    tl.store(Y+rm[:,None]*N+rn[None,:],val.to(tl.float16),
             (rm[:,None]<M)&(rn[None,:]<N))


def compensated(x,digits,*,inverse_scale=None,mode="both",gate=False,
                tile=TILES[0],return_kernel=False):
    q,r,s=digits
    if (mode not in MODES or tile not in TILES or torch.is_grad_enabled()
            or not x.is_cuda or x.dtype!=torch.float16 or not x.is_contiguous()
            or x.ndim not in (2,3) or q.ndim!=2 or r.shape!=q.shape
            or q.dtype!=torch.int8 or r.dtype!=torch.int8
            or q.device!=x.device or r.device!=x.device or s.device!=x.device
            or not q.is_contiguous() or not r.is_contiguous() or not s.is_contiguous()
            or s.dtype!=torch.float32 or s.shape!=(q.shape[0],)
            or q.shape[1]!=x.shape[-1] or not 1<=q.shape[1]<=4864
            or not 1<=q.shape[0]<=9728 or x.numel()==0
            or torch.cuda.get_device_capability(x.device)!=(8,6)
            or (gate and q.shape[0]%2)):
        raise ValueError("Unsupported compensated INT8 inputs")
    m=x.numel()//x.shape[-1]
    if not 1<=m<=256:
        raise ValueError("Unsupported compensated INT8 rows")
    a,ar,sa=activation_digits(x,inverse_scale,residual=bool(MODES[mode]&1))
    n=q.shape[0]//2 if gate else q.shape[0]
    bm,bn,bk,warps,stages=tile
    y=torch.empty((m,n),device=x.device,dtype=torch.float16)
    h=_dot_pair[(triton.cdiv(m,bm)*triton.cdiv(n,bn),)](
        a,ar,q,r,sa,s,y,m,n,q.shape[1],bm,bn,bk,MODES[mode],gate,
        num_warps=warps,num_stages=stages,enable_fp_fusion=False)
    y=y.reshape(*x.shape[:-1],n)
    return (y,h) if return_kernel else y
