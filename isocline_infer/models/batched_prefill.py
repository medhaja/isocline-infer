"""Experimental cold prefill bucketing, independent requests on batch axis.

Only contiguous, equal-length *cold* request segments are coalesced. Historical
or ragged segments retain the existing path; no cross-request attention mask
or extra padded tokens are needed. Explicit Flash backend is opt-in.
"""
from collections import Counter

MODES = ("off", "reference", "flash")
_STATS = Counter()
MIN_LENGTH = 32
MAX_LENGTH = 256
MAX_TOKENS = 4096


def reset_stats():
    _STATS.clear()


def stats():
    return dict(_STATS)


def runs(segments, total):
    """Return tuples of (first segment, exclusive last, width or None).

    Validate the partition; only equally sized contiguous cold segments
    can form a group. Individual segments always retain their original order.
    """
    cursor=0
    for s in segments:
        if s.start!=cursor or s.end<=s.start or s.past_length<0:
            raise ValueError("Invalid packed segment partition")
        cursor=s.end
    if cursor!=total:
        raise ValueError("Packed segments do not cover token rows")
    i=0
    while i<len(segments):
        s=segments[i]
        width=s.end-s.start
        j=i+1
        if s.past_length==0 and MIN_LENGTH<=width<=MAX_LENGTH:
            while j<len(segments) and (j-i+1)*width<=MAX_TOKENS:
                t=segments[j]
                if t.past_length!=0 or t.end-t.start!=width:
                    break
                j+=1
        yield (i,j,width if j-i>1 else None)
        i=j


def enabled(mode,q,cache):
    if mode=="off":
        return False
    if mode not in MODES:
        raise ValueError(f"Invalid batched prefill mode: {mode}")
    import torch
    from isocline_infer.memory.paged_cache import PagedKVCache
    from isocline_infer.models.attention_precision import fp32_attention_enabled
    return (q.is_cuda and q.dtype==torch.float16 and q.ndim==4
            and q.shape[0]==1 and q.shape[1]==14 and q.shape[-1]==64
            and type(cache) is PagedKVCache and cache.dtype==torch.float16
            and not fp32_attention_enabled())


def group_attention(q,k,v,start,end,width,mode):
    """Operate on a single contiguous run, return [1,H,B*L,D]."""
    import torch
    import torch.nn.functional as F
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from isocline_infer.models.paged_attention import grouped_attention
    from isocline_infer.models.prefill_attention import _unsupported
    if (mode not in ("reference","flash") or not MIN_LENGTH<=width<=MAX_LENGTH
            or end-start<2*width or (end-start)%width
            or start<0 or end>q.shape[-2] or end-start>MAX_TOKENS
            or q.ndim!=4 or k.ndim!=4 or v.shape!=k.shape
            or q.shape[0]!=1 or k.shape[0]!=1
            or q.shape[-2]!=k.shape[-2] or q.shape[-1]!=k.shape[-1]):
        raise ValueError("Invalid grouped prefill geometry")
    count=(end-start)//width

    def reshape(t):
        # The batch axis is the request axis, NEVER the head/sequence axis.
        return t[:,:,start:end,:].reshape(t.shape[1],count,width,t.shape[-1]).permute(1,0,2,3)

    qb,kb,vb=map(reshape,(q,k,v))
    path="reference"
    if mode=="flash":
        try:
            # Do not permit a silent fallback to the math backend.
            with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                out=F.scaled_dot_product_attention(qb,kb,vb,dropout_p=0.0,
                    is_causal=True,enable_gqa=qb.shape[1]!=kb.shape[1])
            path="flash"
        except RuntimeError as exc:
            if not _unsupported(exc):
                raise
            _STATS["flash_unsupported"]+=1
            out=grouped_attention(qb,kb,vb,causal=True)
    else:
        out=grouped_attention(qb,kb,vb,causal=True)
    _STATS["groups"]+=1
    _STATS["segments"]+=count
    _STATS["tokens"]+=end-start
    _STATS[path+"_groups"]+=1
    return out.permute(1,0,2,3).reshape(1,q.shape[1],end-start,q.shape[-1])
