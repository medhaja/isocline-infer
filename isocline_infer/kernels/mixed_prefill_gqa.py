"""Direct tiled mixed prefill GQA. SM86/FP16, legacy rounding, causal mask.

One CTA per (16 packed query tokens of a request, query head). Read logical
KV directly from the trusted physical block table. No dense KV gather or
cross-request score matrix. Unlike online FlashAttention, materialize a
bounded <=512-key score tile in registers and round scores and probabilities
to legacy FP16 stages. Numerical reduction order is still experimental.
"""
import torch
import triton
import triton.language as tl


# Metadata views have varying alignment; do not compile a kernel per alignment.
@triton.jit(do_not_specialize=["ROWS"],do_not_specialize_on_alignment=["TABLE","DESC","TILES"])
def _prefill(Q,K,V,TABLE,DESC,TILES,Y,ROWS,NB:tl.constexpr,CAP:tl.constexpr,
             W:tl.constexpr):
    tile=tl.program_id(0)
    h=tl.program_id(1)
    rid=tl.load(TILES+tile*2)
    offset=tl.load(TILES+tile*2+1)
    start=tl.load(DESC+rid*3)
    past=tl.load(DESC+rid*3+1)
    length=tl.load(DESC+rid*3+2)
    local=offset+tl.arange(0,16)
    d=tl.arange(0,64)
    j=tl.arange(0,W)
    present=local<length
    valid=(j<past+length)&(j//16<NB)
    block=tl.load(TABLE+rid*NB+j//16,valid,other=0)
    safe=valid&(block>=0)&(block<CAP)
    slot=block*16+j%16
    q=tl.load(Q+(h*ROWS+start+local[:,None])*64+d[None,:],present[:,None],other=0)
    k=tl.load(K+slot[None,:]*128+(h//7)*64+d[:,None],safe[None,:],other=0)
    scores=tl.dot(q,k,out_dtype=tl.float32)
    scores=(scores.to(tl.float16).to(tl.float32)*0.125).to(tl.float16).to(tl.float32)
    causal=j[None,:]<=past+local[:,None]
    scores=tl.where(safe[None,:]&causal,scores,-float("inf"))
    p=tl.exp(scores-tl.max(scores,axis=1)[:,None])
    p=(p/tl.sum(p,axis=1)[:,None]).to(tl.float16)
    v=tl.load(V+slot[:,None]*128+(h//7)*64+d[None,:],safe[:,None],other=0)
    out=tl.dot(p,v,out_dtype=tl.float32)
    tl.store(Y+(h*ROWS+start+local[:,None])*64+d[None,:],out.to(tl.float16),present[:,None])


def mixed_prefill_gqa(q,k,v,meta):
    from isocline_infer.models.mixed_prefill import MixedPrefill
    if not isinstance(meta,MixedPrefill):
        raise ValueError("Expected trusted mixed prefill metadata")
    table,desc,tiles=meta.table,meta.descriptors,meta.tiles
    if table.ndim!=2:
        raise ValueError("Invalid prefill table")
    n,nb=table.shape
    rows=meta.tokens
    if (not 1<=rows<=4096 or not 1<=n<=rows or nb not in (4,8,16,32)
            or desc.shape!=(n,3) or tiles.ndim!=2 or tiles.shape[1]!=2
            or not n<=tiles.shape[0]<=rows
            or q.shape!=(1,14,rows,64) or not q.is_contiguous()
            or k.ndim!=4 or k.shape[1:]!=(16,2,64) or k.shape!=v.shape
            or not q.is_cuda or q.dtype!=torch.float16 or k.dtype!=q.dtype or v.dtype!=q.dtype
            or not k.is_contiguous() or not v.is_contiguous() or k.shape[0]<=0
            or k.device!=q.device or v.device!=q.device
            or any(t.dtype!=torch.long or t.device!=q.device or not t.is_contiguous()
                   for t in (table,desc,tiles))
            or torch.is_grad_enabled() or torch.cuda.get_device_capability(q.device)!=(8,6)):
        raise ValueError("Unsupported mixed prefill geometry")
    out=torch.empty_like(q)
    width=nb*16
    _prefill[(tiles.shape[0],14)](q,k,v,table,desc,tiles,out,rows,nb,k.shape[0],width,
                                  num_warps=8 if width==512 else 4)
    return out
