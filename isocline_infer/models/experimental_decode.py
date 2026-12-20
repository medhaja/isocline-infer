"""Opt-in, hardware-specific paired gather and Tensor Core GQA dispatch.

Only measured legacy FP16 Qwen (14 query heads, 2 KV heads, D64) graph
shapes are eligible. No metadata readback or autotuning during capture.
Unsupported shapes, CPU, grad, and other cache formats retain old routes.
"""
import os
from collections import Counter

FLAG="ISOCLINE_INFER_EXPERIMENTAL_DECODE"
MODES=("off","paired","direct","value")
# (paired head-major block rows, direct warps). C16/256 choices
# follow stable repeat; C32/256 and C32/512 reproduced across sweeps.
TILES={
    (1,64):(8,4),
    (1,256):(8,4),
    (4,128):(8,8),
    (4,256):(8,4),
    (16,128):(4,8),
    (16,256):(16,8),
    (32,128):(4,8),
    (32,256):(32,4),
    (32,512):(16,8),
}
VALUE_SHAPES=frozenset(((16,256),(32,256)))
_CALLS=Counter()
_VALUE_CALLS=Counter()


def mode():
    value=os.environ.get(FLAG,"off")
    if value not in MODES:
        raise ValueError(f"{FLAG} must be off, paired, direct or value")
    return value


def reset_stats():
    _CALLS.clear()
    _VALUE_CALLS.clear()


def stats():
    result=dict(mode=mode(),host_calls=sum(_CALLS.values()),calls_by_shape=dict(_CALLS))
    if result["mode"]=="value":
        result["value_calls_by_shape"]=dict(_VALUE_CALLS)
    return result


def select_tile(selected,rows,width):
    if selected not in MODES:
        raise ValueError("Unknown experimental decode mode")
    tile=TILES.get((rows,width))
    if selected=="off" or tile is None:
        return None
    return tile[1 if selected=="direct" else 0]


def paired_attention(torch,q,k,v,valid):
    b,w=valid.shape
    queries=q.permute(2,1,0,3).reshape(b,2,7,1,64)
    scores=torch.einsum("bhgtd,bhsd->bhgts",queries,k)/8.0
    scores=scores.masked_fill(~valid[:,None,None,None,:],float("-inf"))
    probs=torch.softmax(scores.float(),dim=-1).to(q.dtype)
    out=torch.einsum("bhgts,bhsd->bhgtd",probs,v)
    return out.reshape(b,14,1,64).permute(2,1,0,3)


def try_decode(q,cache,layer_idx,metadata):
    selected=mode()
    if selected=="off":
        return None
    import torch
    from isocline_infer.memory.paged_cache import PagedKVCache
    from isocline_infer.models.attention_precision import fp32_attention_enabled
    if (torch.is_grad_enabled() or fp32_attention_enabled() or type(cache) is not PagedKVCache
            or getattr(cache,"kv_format","fp16")!="fp16"
            or q.ndim!=4 or not q.is_cuda or q.dtype!=torch.float16
            or q.shape[0]!=1 or q.shape[1]!=14 or q.shape[3]!=64
            or torch.cuda.get_device_capability(q.device)!=(8,6)):
        return None
    slots,valid=metadata
    if (valid.ndim!=2 or valid.shape[0]!=q.shape[2] or slots.ndim!=1
            or slots.numel()!=valid.numel() or slots.dtype!=torch.long or valid.dtype!=torch.bool
            or slots.device!=q.device or valid.device!=q.device
            or not slots.is_contiguous() or not valid.is_contiguous()):
        return None
    b,w=valid.shape
    tile=select_tile(selected,b,w)
    if tile is None:
        return None
    keys,values=cache.keys,cache.values
    if (keys.ndim!=5 or keys.shape!=values.shape or keys.shape[-2:]!=(2,64)
            or not 0<=layer_idx<keys.shape[0] or keys.shape[1]<=0 or keys.shape[2]!=16
            or keys.device!=q.device or values.device!=q.device
            or keys.dtype!=torch.float16 or values.dtype!=torch.float16
            or not keys.is_contiguous() or not values.is_contiguous()):
        return None
    # Imported only after all eligibility guards. Do not silently fall back
    # on a kernel failure after launch; errors must surface to the executor.
    from isocline_infer.kernels.paired_kv_gather import gather_pair,direct_gqa
    k=keys[layer_idx].view(-1,2,64)
    v=values[layer_idx].view(-1,2,64)
    if selected=="value" and (b,w) in VALUE_SHAPES:
        from isocline_infer.kernels.staged_gqa import value_direct
        br,warps=TILES[(b,w)]
        out=value_direct(q,k,v,slots,valid,block_rows=br,warps=warps)
        _VALUE_CALLS[f"{b}x{w}"]+=1
    elif selected in ("paired","value"):
        k,v=gather_pair(k,v,slots,b,w,head_major=True,block_rows=tile)
        out=paired_attention(torch,q,k,v,valid)
    else:
        out=direct_gqa(q,k,v,slots,valid,warps=tile)
    _CALLS[f"{b}x{w}"]+=1
    return out
