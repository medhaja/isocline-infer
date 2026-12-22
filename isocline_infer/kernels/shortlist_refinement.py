"""GPU-side FP16 correction of only plausible vocabulary tiles.

Input upper/lower estimates are from the screened INT8 head. Uncertain
rows rescore every token in tiles whose upper bound reaches the current
winner's lower estimate, always including its own tile. All-inactive
CTAs skip FP16 weight loads and dot products. Recheck the updated winner
against every rescored competitor and all omitted tile estimates. Any
remaining uncertain row still requires an external FP16 fallback.
The guard is empirical, not a formal proof of cuBLAS parity.
"""
import torch
import triton
import triton.language as tl

REFINE_ROWS=(16,32)


@triton.jit
def _refine(X,W,UPPER,LOWER,ORIG,CLEAR,XN,WN,PART,IDS,OTHER,HITS,
            M:tl.constexpr,N:tl.constexpr,K:tl.constexpr,NT:tl.constexpr,
            BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr):
    pm=tl.program_id(0);pn=tl.program_id(1)
    rm=pm*BM+tl.arange(0,BM)
    rn=pn*BN+tl.arange(0,BN)
    rk=tl.arange(0,BK)
    clear=tl.load(CLEAR+rm,rm<M,other=1)
    uncertain=(rm<M)&(~clear)
    upper=tl.load(UPPER+rm*(NT*2)+pn*2,rm<M,other=-float("inf"))
    lower=tl.load(LOWER+rm,rm<M,other=float("inf"))
    orig=tl.load(ORIG+rm,rm<M,other=-1)
    active=uncertain&((upper>=lower)|(orig//BN==pn))
    count=tl.sum(active.to(tl.int32),axis=0)
    best=tl.full((BM,),-float("inf"),tl.float32)
    idx=tl.full((BM,),N,tl.int32)
    other=upper
    if count>0:
        acc=tl.full((BM,BN),0,tl.float32)
        for step in range(tl.cdiv(K,BK)):
            kk=step*BK+rk
            a=tl.load(X+rm[:,None]*K+kk[None,:],active[:,None]&(kk[None,:]<K),other=0)
            w=tl.load(W+rn[None,:]*K+kk[:,None],(rn[None,:]<N)&(kk[:,None]<K),other=0)
            acc=tl.dot(a,w,acc)
        valid=active[:,None]&(rn[None,:]<N)
        score=tl.where(valid,acc.to(tl.float16).to(tl.float32),-float("inf"))
        best=tl.max(score,axis=1)
        idx=tl.min(tl.where(valid&(score==best[:,None]),rn[None,:],N),axis=1)
        xn=tl.load(XN+rm,rm<M,other=0)
        wn=tl.load(WN+rn,rn<N,other=0)
        guard=.001*(xn[:,None]*wn[None,:]+1.0)
        # For active tiles, track largest other candidate upper estimate.
        # For skipped rows in this CTA retain original omitted upper.
        candidate_upper=tl.max(tl.where(valid&(rn[None,:]!=idx[:,None]),
                                        score+guard,-float("inf")),axis=1)
        other=tl.where(active,candidate_upper,upper)
    tl.store(PART+rm*NT+pn,best.to(tl.float16),uncertain)
    tl.store(IDS+rm*NT+pn,idx,uncertain)
    tl.store(OTHER+rm*NT+pn,other,uncertain)
    tl.store(HITS+pm*NT+pn,(count>0).to(tl.int32))


@triton.jit
def _finish(PART,IDS,OTHER,XN,WN,ORIG,ORIG_SCORE,CLEAR,OUT,VALUE,NEW_CLEAR,
            N:tl.constexpr,NT:tl.constexpr,B:tl.constexpr):
    row=tl.program_id(0)
    clear=tl.load(CLEAR+row)
    orig=tl.load(ORIG+row)
    orig_score=tl.load(ORIG_SCORE+row)
    if clear:
        tl.store(OUT+row,orig)
        tl.store(VALUE+row,orig_score)
        tl.store(NEW_CLEAR+row,True)
    else:
        j=tl.arange(0,B)
        score=tl.load(PART+row*NT+j,j<NT,other=-float("inf")).to(tl.float32)
        idx=tl.load(IDS+row*NT+j,j<NT,other=N)
        other=tl.load(OTHER+row*NT+j,j<NT,other=-float("inf"))
        valid=(j<NT)&(idx>=0)&(idx<N)
        best=tl.max(tl.where(valid,score,-float("inf")),axis=0)
        token=tl.min(tl.where(valid&(score==best),idx,N),axis=0)
        xn=tl.load(XN+row)
        wn=tl.load(WN+idx,valid,other=0)
        guard=.001*(xn*wn+1.0)
        lower=tl.min(tl.where(valid&(idx==token),score-guard,float("inf")),axis=0)
        other_best=tl.max(tl.where(valid&(idx!=token),score+guard,-float("inf")),axis=0)
        omitted=tl.max(other,axis=0)
        ok=(token<N)&(lower>tl.maximum(other_best,omitted))
        tl.store(OUT+row,tl.where(token<N,token.to(tl.int64),orig))
        tl.store(VALUE+row,tl.where(token<N,best,orig_score.to(tl.float32)).to(tl.float16))
        tl.store(NEW_CLEAR+row,ok)


def refine(x,weight,wn,ids,scores,clear,bounds,*,rows_tile=16,return_kernel=False):
    upper,lower,xn,bn=bounds
    if (x.ndim!=2 or not x.is_cuda or x.dtype!=torch.float16 or not x.is_contiguous()
            or weight.ndim!=2 or weight.shape[1]!=x.shape[1] or weight.dtype!=x.dtype
            or not weight.is_contiguous() or weight.device!=x.device or torch.is_grad_enabled()
            or not 1<=x.shape[0]<=256 or not 1<=x.shape[1]<=4096
            or not 1<=weight.shape[0]<=262144 or bn not in (128,256)
            or rows_tile not in REFINE_ROWS or torch.cuda.get_device_capability(x.device)!=(8,6)):
        raise ValueError("Unsupported shortlist refinement geometry")
    m,k=x.shape;n=weight.shape[0];nt=triton.cdiv(n,bn)
    for t,shape,dtype in ((wn,(n,),torch.float32),(ids,(m,),torch.long),
            (scores,(m,),torch.float16),(clear,(m,),torch.bool),
            (upper,(m,nt*2),torch.float32),(lower,(m,),torch.float32),(xn,(m,),torch.float32)):
        if t.shape!=shape or t.dtype!=dtype or t.device!=x.device or not t.is_contiguous():
            raise ValueError("Invalid shortlist state")
    part=torch.empty((m,nt),device=x.device,dtype=torch.float16)
    tokens=torch.empty((m,nt),device=x.device,dtype=torch.int32)
    other=torch.empty((m,nt),device=x.device,dtype=torch.float32)
    pm=triton.cdiv(m,rows_tile)
    hits=torch.empty((pm,nt),device=x.device,dtype=torch.int32)
    h=_refine[(pm,nt)](x,weight,upper,lower,ids,clear,xn,wn,part,tokens,other,hits,
                       m,n,k,nt,rows_tile,bn,32,num_warps=4 if bn==128 else 8,num_stages=3)
    out=torch.empty_like(ids);value=torch.empty_like(scores);new_clear=torch.empty_like(clear)
    _finish[(m,)](part,tokens,other,xn,wn,ids,scores,clear,out,value,new_clear,n,nt,
                  triton.next_power_of_2(nt),num_warps=4)
    stats=torch.stack(((~clear).sum(dtype=torch.int32),hits.sum(dtype=torch.int32)))
    result=(out,value,new_clear,stats,pm*nt)
    return (*result,h) if return_kernel else result


def refined_head(x,weight,prepared,*,inverse_scale=None,tile=(64,128,64,4,3),
                 shortlist=64,rows_tile=16):
    from isocline_infer.kernels.shortlist_greedy_head import shortlisted_head
    ids,scores,clear,bounds=shortlisted_head(x,weight,prepared,inverse_scale=inverse_scale,
                                             tile=tile,shortlist=shortlist,return_bounds=True)
    return refine(x,weight,prepared[2],ids,scores,clear,bounds,rows_tile=rows_tile)
