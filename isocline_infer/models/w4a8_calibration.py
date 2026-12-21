"""Experimental full-Hessian G64 PTQ for native W4A8.

Calibrate against the *effective* dynamic INT8 activation rows and smoothed
W8A8 weights of the existing control. Keep the exact native G64 weight/scale
format. GPTQ-style error feedback uses a damped inverse Hessian over all K,
including cross-group compensation. Candidate selection uses the undamped
calibration quadratic against the actual W8A8 weight target.
"""
from hashlib import sha256
import json
import math
import time

GROUP=64
DAMPING=.01
RATIOS=(1.,.95,.9,.85,.8,.75,.7)


def calibration_ids_hash(ids):
    return sha256(json.dumps(ids,separators=(",",":")).encode()).hexdigest()


def collect_hessians(model,model_path,*,group_size=64,head_only=False):
    import torch
    from isocline_infer.kernels.w8a8_triton import quantize_activations
    from isocline_infer.models.tokenizer import Tokenizer
    from isocline_infer.models.w8a8_smoothing import CALIBRATION
    if model.training or model.w8a8_mode!="smooth_combined" or hasattr(model,"w4a8_mode"):
        raise ValueError("Calibrate the frozen smooth W8A8 control before W4A8 preparation")
    if group_size not in (32,64) or (group_size==32 and not head_only):
        raise ValueError("Require G64 or head-only G32 calibration")
    tok=Tokenizer(model_path)
    ids=[list(tok.encode_chat([{"role":"user","content":t}])) for t in CALIBRATION]
    ids += [list(tok.encode(t)) for t in CALIBRATION]
    if any(not row for row in ids):
        raise ValueError("Empty calibration sequence")
    stats={}
    counts={}
    handles=[]
    def record(name,x,inverse):
        x=x.reshape(-1,x.shape[-1]).contiguous()
        a,sa=quantize_activations(x,inverse)
        z=a.float()*sa[:,None]
        gram=z.T@z
        if name not in stats:
            stats[name]=gram
            counts[name]=len(z)
        else:
            stats[name].add_(gram)
            counts[name]+=len(z)
    try:
        with torch.no_grad():
            for i,layer in enumerate([] if head_only else model.model.layers):
                gate=layer.mlp.w8a8_gate_up
                handles.append(gate.register_forward_pre_hook(
                    lambda mod,args,n=f"{i}.gate_up":record(n,args[0],mod.w8a8_inverse)))
            for row in ids:
                x=torch.tensor([row],device=model.lm_head.weight.device,dtype=torch.long)
                h=model.model(x)
                record("head",h,model.lm_head.w8a8_inverse)
    finally:
        for handle in handles:
            handle.remove()
    expected={"head"} if head_only else {"head"}|{f"{i}.gate_up" for i in range(24)}
    tokens=sum(map(len,ids))
    if set(stats)!=expected or any(counts[k]!=tokens for k in expected):
        raise RuntimeError("Incomplete W4A8 activation calibration")
    result={}
    for key,h in stats.items():
        h=h/tokens
        if not torch.isfinite(h).all().item():
            raise RuntimeError("Nonfinite activation covariance")
        result[key]=h
    report=dict(method="full_hessian_w8_target",calibration_sha256=calibration_ids_hash(ids),
                sequences=len(ids),tokens=tokens,projections=len(result),damping=DAMPING,
                group_size=group_size,ratios=list(RATIOS))
    if report["calibration_sha256"]!=model.w8a8_calibration["calibration_sha256"]:
        raise RuntimeError("Calibration corpus mismatch")
    return result,report


def prepare_hessian(hessian,k,device,damping=DAMPING):
    import torch
    if (hessian.shape!=(k,k) or not math.isfinite(damping) or damping<=0
            or not hessian.is_floating_point()):
        raise ValueError("Invalid full Hessian")
    h=hessian.detach().to(device=device,dtype=torch.float32)
    if (not torch.isfinite(h).all().item() or (h.diagonal()<0).any().item()
            or not torch.allclose(h,h.T,rtol=1e-4,atol=1e-6)):
        raise ValueError("Invalid covariance")
    h=(h+h.T)*.5
    peak=h.diagonal().max().clamp_min(1e-8)
    h=h/peak
    hd=h.clone()
    hd.diagonal().add_((h.diagonal().mean()*damping).clamp_min(1e-6))
    l,info=torch.linalg.cholesky_ex(hd)
    if info.item()!=0:
        raise ValueError("Damped Hessian is not positive definite")
    inv=torch.cholesky_inverse(l)
    u,info=torch.linalg.cholesky_ex((inv+inv.T)*.5,upper=True)
    if info.item()!=0 or not torch.isfinite(u).all().item():
        raise ValueError("Inverse Hessian factorization failed")
    return h,u


def _maxabs(w):
    import torch
    peak=w.abs().amax(dim=-1)
    s=torch.where(peak==0,torch.ones_like(peak),peak/7)
    return (w/s.unsqueeze(-1)).round().clamp(-7,7),s


def _scale_search(w,importance):
    """Diagonal-weighted clipping + fixed-code least-squares refinement."""
    import torch
    q,s=_maxabs(w)
    base=s
    def loss(q,s):
        return ((w-q*s.unsqueeze(-1)).square()*importance).sum(-1)
    best=loss(q,s)
    for ratio in RATIOS:
        trial=base*ratio
        codes=(w/trial.unsqueeze(-1)).round().clamp(-7,7)
        err=loss(codes,trial)
        keep=err<best
        q=torch.where(keep.unsqueeze(-1),codes,q)
        s=torch.where(keep,trial,s)
        best=torch.minimum(err,best)
        denom=(codes.square()*importance).sum(-1)
        numer=(codes*w*importance).sum(-1)
        refined=torch.where(denom>0,(numer/denom.clamp_min(1e-20)).clamp_min(1e-12),trial)
        codes=(w/refined.unsqueeze(-1)).round().clamp(-7,7)
        err=loss(codes,refined)
        keep=err<best
        q=torch.where(keep.unsqueeze(-1),codes,q)
        s=torch.where(keep,refined,s)
        best=torch.minimum(err,best)
    return q,s


def quantize_hessian_w4(raw,q8,s8,inverse,hessian,*,row_chunk=8192,damping=DAMPING,
                        group_size=64,covariance_mix=1.0):
    """Return [N,K/2] uint8 nibbles and [K/group_size,N] FP32 scales.

    Baseline: old maxabs quantization of smoothed raw weights. Competing
    candidates: diagonal-weighted MSE of W8 target, and full GPTQ-style
    compensated codes. Select the lowest measured full covariance objective
    *per output row* (not per group, since off-diagonal groups interact).
    """
    import torch
    if group_size not in (32,64) or not math.isfinite(covariance_mix) or not 0<=covariance_mix<=1:
        raise ValueError("Invalid group size or covariance mix")
    if (raw.ndim!=2 or not raw.is_cuda or raw.dtype!=torch.float16
            or not raw.is_contiguous() or min(raw.shape)<=0 or raw.shape[1]%group_size
            or raw.shape[1]>4864 or q8.shape!=raw.shape or q8.dtype!=torch.int8
            or s8.shape!=(raw.shape[0],) or s8.dtype!=torch.float32
            or inverse.shape!=(raw.shape[1],) or inverse.dtype!=torch.float32
            or any(t.device!=raw.device or not t.is_contiguous() for t in (q8,s8,inverse))
            or not isinstance(row_chunk,int) or row_chunk<1):
        raise ValueError("Invalid calibration weight geometry")
    if not bool((torch.isfinite(s8)&(s8>0)).all().item()) or not bool((torch.isfinite(inverse)&(inverse>0)).all().item()):
        raise ValueError("Invalid W8A8 scales")
    if torch.backends.cuda.matmul.allow_tf32:
        raise ValueError("Disable TF32 for deterministic calibration objective")
    n,k=raw.shape
    groups=k//group_size
    # Blend the activation covariance with an isotropic weight-reconstruction
    # objective. This regularizes directions underrepresented by the small
    # calibration corpus without changing the packed inference format.
    if covariance_mix!=1.0:
        hessian=hessian.to(device=raw.device,dtype=torch.float32)
        if hessian.shape!=(k,k) or not torch.isfinite(hessian).all().item() or not torch.allclose(hessian,hessian.T,rtol=1e-4,atol=1e-6) or (hessian.diagonal()<0).any().item():
            raise ValueError("Invalid covariance")
        hessian=hessian*covariance_mix+torch.eye(k,device=raw.device)*((1-covariance_mix)*hessian.diagonal().mean())
    h,u=prepare_hessian(hessian,k,raw.device,damping)
    imp=h.diagonal().clamp_min(1e-8).reshape(groups,group_size)
    packed=torch.empty((n,k//2),device=raw.device,dtype=torch.uint8)
    scales=torch.empty((groups,n),device=raw.device,dtype=torch.float32)
    totals=torch.zeros(6,device=raw.device,dtype=torch.float64)
    start_time=time.perf_counter()
    with torch.no_grad():
        for lo in range(0,n,row_chunk):
            hi=min(n,lo+row_chunk)
            w=q8[lo:hi].float()*s8[lo:hi,None]
            rw=(raw[lo:hi].float()*inverse.reciprocal()).reshape(-1,groups,group_size)
            base_q,base_s=_maxabs(rw)
            del rw
            diag_q,diag_s=_scale_search(w.reshape(-1,groups,group_size),imp)
            work=w.clone()
            cq=torch.empty_like(w)
            cs=torch.empty_like(diag_s)
            # Full-Hessian error compensation across scale groups.
            for gi in range(groups):
                begin=gi*group_size
                end=begin+group_size
                block=work[:,begin:end].clone()
                _,s=_scale_search(block,imp[gi])
                cs[:,gi]=s
                errors=torch.empty_like(block)
                for j in range(group_size):
                    i=begin+j
                    col=block[:,j]
                    code=(col/s).round().clamp(-7,7)
                    cq[:,i]=code
                    err=(col-code*s)/u[i,i]
                    errors[:,j]=err
                    if j+1<group_size:
                        block[:,j+1:].sub_(err[:,None]*u[i,i+1:end])
                if end<k:
                    work[:,end:].sub_(errors@u[begin:end,end:])
            del work
            cq=cq.reshape(-1,groups,group_size)
            def objective(q,s):
                error=w-(q*s.unsqueeze(-1)).reshape(-1,k)
                return ((error@h)*error).sum(-1).clamp_min(0)
            b=objective(base_q,base_s)
            d=objective(diag_q,diag_s)
            c=objective(cq,cs)
            if not bool(torch.isfinite(torch.stack((b,d,c))).all().item()):
                raise RuntimeError("Nonfinite W4A8 candidate loss")
            use_diag=d<b
            cost=torch.where(use_diag,d,b)
            use_gptq=c<cost
            best_q=torch.where(use_diag[:,None,None],diag_q,base_q)
            best_s=torch.where(use_diag[:,None],diag_s,base_s)
            best_q=torch.where(use_gptq[:,None,None],cq,best_q)
            best_s=torch.where(use_gptq[:,None],cs,best_s)
            best=torch.where(use_gptq,c,cost)
            q=best_q.reshape(-1,k).to(torch.int16)
            packed[lo:hi]=((q[:,::2]&15)|((q[:,1::2]&15)<<4)).to(torch.uint8)
            scales[:,lo:hi]=best_s.T
            totals[0]+=b.sum(dtype=torch.float64)
            totals[1]+=d.sum(dtype=torch.float64)
            totals[2]+=c.sum(dtype=torch.float64)
            totals[3]+=best.sum(dtype=torch.float64)
            totals[4]+=(use_diag&~use_gptq).sum()
            totals[5]+=use_gptq.sum()
    base,diag,gptq,best,nd,ng=totals.tolist()
    if not all(math.isfinite(v) for v in (base,diag,gptq,best,nd,ng)):
        raise RuntimeError("Invalid W4A8 calibration diagnostics")
    return packed,scales,dict(rows=n,group_size=group_size,covariance_mix=covariance_mix,baseline_loss=base,diagonal_loss=diag,
                              gptq_loss=gptq,selected_loss=best,diagonal_rows=int(nd),
                              gptq_rows=int(ng),baseline_rows=n-int(nd)-int(ng),
                              relative_loss=best/base if base>0 else 0.,
                              seconds=time.perf_counter()-start_time)
