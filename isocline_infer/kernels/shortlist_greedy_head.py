"""Experimental screened INT8 vocabulary shortlist with FP16 rescoring.

The integer projection emits two per-tile upper-ranked candidates, not a
full vocabulary tensor. Choose a fixed global shortlist, rescore original
FP16 weights using FP32 reductions, and flag ambiguous selection using
quantization norm bounds plus a conservative numerical margin. Screen
clearance is an experimental diagnostic, NOT a proof of cuBLAS parity.
No fallback or serving dispatch in this kernel.
"""
import torch
import triton
import triton.language as tl

TILES=((16,128,64,4,3),(32,128,64,4,3),(64,128,64,4,3),
       (32,256,64,8,3),(32,128,128,4,2))
SHORTLISTS=(8,16,32,64)
# Numerical guard includes a conservative allowance for FP32 accumulation,
# FP16 rounding and smoothing operations on the tested finite SM86 inputs.
# It is not a formally derived bound for every possible cuBLAS algorithm.
GUARD=.001


@torch.no_grad()
def prepare_weight(weight,scale=None,chunk_rows=1024):
    from isocline_infer.kernels.w8a8_triton import quantize_weights
    if (weight.ndim!=2 or not weight.is_cuda or weight.dtype!=torch.float16
            or not weight.is_contiguous() or not 1<=weight.shape[1]<=4096
            or not 1<=weight.shape[0]<=262144 or chunk_rows<1):
        raise ValueError("Expected ordinary finite FP16 vocabulary weights")
    q,s=quantize_weights(weight,chunk_rows=chunk_rows,input_scale=scale)
    n=weight.shape[0]
    wn=torch.empty(n,device=weight.device,dtype=torch.float32)
    wr=torch.empty_like(wn);wq=torch.empty_like(wn)
    for start in range(0,n,chunk_rows):
        end=min(start+chunk_rows,n)
        orig=weight[start:end].float()
        sm=orig if scale is None else orig*scale
        approx=q[start:end].float()*s[start:end,None]
        wn[start:end]=orig.norm(dim=-1)
        wr[start:end]=(sm-approx).norm(dim=-1)
        wq[start:end]=approx.norm(dim=-1)
    return q,s,wn,wr,wq


@triton.jit
def _quant(X,Q,S,XN,SN,RES,INV,K:tl.constexpr,B:tl.constexpr,SMOOTH:tl.constexpr):
    row=tl.program_id(0)
    k=tl.arange(0,B)
    orig=tl.load(X+row*K+k,k<K,other=0).to(tl.float32)
    a=orig
    if SMOOTH:
        a=orig*tl.load(INV+k,k<K,other=1.0)
    mx=tl.max(tl.abs(a),axis=0)
    sc=tl.where(mx==0,1.0,tl.div_rn(mx,127.0))
    v=tl.div_rn(a,sc)
    f=tl.floor(v)
    frac=v-f
    plus=(frac>0.5)|((frac==0.5)&((f.to(tl.int32)&1)!=0))
    q=tl.minimum(tl.maximum(f+plus.to(tl.float32),-127.0),127.0).to(tl.int8)
    err=a-q.to(tl.float32)*sc
    tl.store(Q+row*K+k,q,k<K)
    tl.store(S+row,sc)
    tl.store(XN+row,tl.sqrt(tl.sum(orig*orig,axis=0)))
    tl.store(SN+row,tl.sqrt(tl.sum(a*a,axis=0)))
    tl.store(RES+row,tl.sqrt(tl.sum(err*err,axis=0)))


@triton.jit
def _screen(A,W,AS,WS,XN,SN,AR,WN,WR,WQ,UPPER,IDS,OMIT,
            M:tl.constexpr,N:tl.constexpr,K:tl.constexpr,NT:tl.constexpr,
            BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr):
    pm=tl.program_id(0)
    pn=tl.program_id(1)
    rm=pm*BM+tl.arange(0,BM)
    rn=pn*BN+tl.arange(0,BN)
    rk=tl.arange(0,BK)
    acc=tl.full((BM,BN),0,tl.int32)
    for step in range(tl.cdiv(K,BK)):
        kk=step*BK+rk
        a=tl.load(A+rm[:,None]*K+kk[None,:],(rm[:,None]<M)&(kk[None,:]<K),other=0)
        w=tl.load(W+rn[None,:]*K+kk[:,None],(rn[None,:]<N)&(kk[:,None]<K),other=0)
        acc=tl.dot(a,w,acc)
    sa=tl.load(AS+rm,rm<M,other=0)
    sw=tl.load(WS+rn,rn<N,other=0)
    xn=tl.load(XN+rm,rm<M,other=0)
    sn=tl.load(SN+rm,rm<M,other=0)
    ar=tl.load(AR+rm,rm<M,other=0)
    wn=tl.load(WN+rn,rn<N,other=0)
    wr=tl.load(WR+rn,rn<N,other=0)
    wq=tl.load(WQ+rn,rn<N,other=0)
    approx=acc.to(tl.float32)*sa[:,None]*sw[None,:]
    # |x_s*w_s - xhat*what| <= ||x_s||*||w_s-what|| +
    # ||x_s-xhat||*||what||. Inflate residual bound and add guard.
    bound=1.01*(sn[:,None]*wr[None,:]+ar[:,None]*wq[None,:])
    upper=approx+bound+.001*(xn[:,None]*wn[None,:]+1.0)
    upper=tl.where(rn[None,:]<N,upper,-float("inf"))
    # Select two candidates per tile by upper score, with deterministic
    # within-tile ties. Retain the maximum omitted upper score.
    for i in tl.static_range(2):
        best=tl.max(upper,axis=1)
        idx=tl.min(tl.where((upper==best[:,None])&(rn[None,:]<N)&(best[:,None]!=-float("inf")),rn[None,:],N),axis=1)
        tl.store(UPPER+rm*(NT*2)+pn*2+i,best,rm<M)
        tl.store(IDS+rm*(NT*2)+pn*2+i,idx,rm<M)
        upper=tl.where(rn[None,:]==idx[:,None],-float("inf"),upper)
    tl.store(OMIT+rm*NT+pn,tl.max(upper,axis=1),rm<M)


@triton.jit
def _rescore(X,W,IDS,XN,WN,SCORES,ERROR,N:tl.constexpr,K:tl.constexpr,
             L:tl.constexpr,B:tl.constexpr):
    row=tl.program_id(0)
    col=tl.program_id(1)
    token=tl.load(IDS+row*L+col)
    k=tl.arange(0,B)
    x=tl.load(X+row*K+k,k<K,other=0).to(tl.float32)
    w=tl.load(W+token*K+k,(token<N)&(token>=0)&(k<K),other=0).to(tl.float32)
    score=tl.sum(x*w,axis=0)
    score=tl.where((token<N)&(token>=0),score,-float("inf"))
    xn=tl.load(XN+row)
    wn=tl.load(WN+token,(token<N)&(token>=0),other=0)
    tl.store(SCORES+row*L+col,score.to(tl.float16))
    tl.store(ERROR+row*L+col,.001*(xn*wn+1.0))


@triton.jit
def _winner(IDS,SCORES,ERROR,OMIT,OUT,VALUE,CLEAR,LOWER,N:tl.constexpr,L:tl.constexpr):
    row=tl.program_id(0)
    col=tl.arange(0,L)
    token=tl.load(IDS+row*L+col)
    score=tl.load(SCORES+row*L+col).to(tl.float32)
    err=tl.load(ERROR+row*L+col)
    valid=(token>=0)&(token<N)
    best=tl.max(tl.where(valid,score,-float("inf")),axis=0)
    idx=tl.min(tl.where(valid&(score==best),token,N),axis=0)
    lower=tl.min(tl.where(valid&(token==idx),score-err,float("inf")),axis=0)
    other=tl.max(tl.where(valid&(token!=idx),score+err,-float("inf")),axis=0)
    excluded=tl.load(OMIT+row)
    clear=(idx<N)&(lower>tl.maximum(other,excluded))
    tl.store(OUT+row,idx.to(tl.int64))
    tl.store(VALUE+row,best.to(tl.float16))
    tl.store(CLEAR+row,clear)
    tl.store(LOWER+row,lower)


def shortlisted_head(x,weight,prepared,*,inverse_scale=None,tile=TILES[1],
                     shortlist=32,return_kernel=False,return_bounds=False):
    q,s,wn,wr,wq=prepared
    if (x.ndim!=2 or x.dtype!=torch.float16 or not x.is_cuda or not x.is_contiguous()
            or not 1<=x.shape[0]<=256 or not 1<=x.shape[1]<=4096 or torch.is_grad_enabled()
            or weight.ndim!=2 or weight.shape[1]!=x.shape[1] or not weight.is_contiguous()
            or weight.device!=x.device or weight.dtype!=x.dtype
            or q.shape!=weight.shape or q.dtype!=torch.int8 or not q.is_contiguous() or q.device!=x.device
            or not 1<=q.shape[0]<=262144 or tile not in TILES or shortlist not in SHORTLISTS
            or torch.cuda.get_device_capability(x.device)!=(8,6)
            or any(t.shape!=(q.shape[0],) or t.dtype!=torch.float32 or not t.is_contiguous()
                   or t.device!=x.device for t in (s,wn,wr,wq))):
        raise ValueError("Unsupported screened vocabulary projection")
    m,k=x.shape;n=weight.shape[0]
    if inverse_scale is not None and (inverse_scale.shape!=(k,) or inverse_scale.dtype!=torch.float32
            or inverse_scale.device!=x.device or not inverse_scale.is_contiguous()):
        raise ValueError("Invalid inverse scale")
    bm,bn,bk,warps,stages=tile
    nt=triton.cdiv(n,bn)
    if 2*nt<=shortlist:
        raise ValueError("Shortlist requires more tile candidates than global capacity")
    a=torch.empty((m,k),device=x.device,dtype=torch.int8)
    sa=torch.empty(m,device=x.device,dtype=torch.float32)
    xn=torch.empty_like(sa);sn=torch.empty_like(sa);ar=torch.empty_like(sa)
    block=triton.next_power_of_2(k)
    _quant[(m,)](x,a,sa,xn,sn,ar,inverse_scale if inverse_scale is not None else sa,k,block,
                 inverse_scale is not None,num_warps=4,enable_fp_fusion=False)
    upper=torch.empty((m,nt*2),device=x.device,dtype=torch.float32)
    ids=torch.empty((m,nt*2),device=x.device,dtype=torch.int32)
    omit=torch.empty((m,nt),device=x.device,dtype=torch.float32)
    h=_screen[(triton.cdiv(m,bm),nt)](a,q,sa,s,xn,sn,ar,wn,wr,wq,upper,ids,omit,
                     m,n,k,nt,bm,bn,bk,num_warps=warps,num_stages=stages)
    values,indices=upper.topk(shortlist+1,dim=-1,sorted=True)
    selected=ids.gather(1,indices[:,:shortlist]).contiguous()
    excluded=torch.maximum(values[:,-1],omit.amax(dim=-1)).contiguous()
    scores=torch.empty((m,shortlist),device=x.device,dtype=torch.float16)
    errors=torch.empty((m,shortlist),device=x.device,dtype=torch.float32)
    _rescore[(m,shortlist)](x,weight,selected,xn,wn,scores,errors,n,k,shortlist,block,num_warps=4)
    out=torch.empty((m,),device=x.device,dtype=torch.long)
    value=torch.empty((m,),device=x.device,dtype=torch.float16)
    clear=torch.empty((m,),device=x.device,dtype=torch.bool)
    lower=torch.empty(m,device=x.device,dtype=torch.float32)
    _winner[(m,)](selected,scores,errors,excluded,out,value,clear,lower,n,shortlist,num_warps=4)
    if return_bounds:
        if return_kernel:
            raise ValueError("Choose bounds or kernel handle")
        return out,value,clear,(upper,lower,xn,bn)
    return (out,value,clear,h) if return_kernel else (out,value,clear)
