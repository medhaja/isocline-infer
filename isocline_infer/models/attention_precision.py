"""Opt-in FP32 score/softmax/value accumulation for FP16 activation outliers.

Do not replace inf/NaN with zeros or clamp activations. Inputs must still be
finite; the mode fixes overflow in the score/output arithmetic itself.
"""
import math
import os
import torch


def fp32_attention_enabled():
    mode=os.environ.get("ISOCLINE_INFER_ATTENTION_PRECISION","legacy")
    if mode not in ("legacy","fp32"):
        raise ValueError("ISOCLINE_INFER_ATTENTION_PRECISION must be legacy or fp32")
    return mode=="fp32"


def stable_grouped_attention(q,k,v,causal=True,*,tile=128):
    batch,heads,q_len,dim=q.shape
    kv_heads=k.shape[1]
    k_len=k.shape[-2]
    if heads%kv_heads or q_len<=0 or k_len<=0 or (causal and q_len>k_len):
        raise ValueError("Invalid GQA geometry")
    if tile<1:raise ValueError("Invalid attention tile")
    groups=heads//kv_heads
    # Cast BEFORE the dot product. Casting already-overflowed scores is too late.
    queries=q.float().reshape(batch,kv_heads,groups,q_len,dim)
    keys=k.float()
    values=v.float()
    output=torch.empty((batch,kv_heads,groups,q_len,dim),device=q.device,dtype=q.dtype)
    positions=torch.arange(k_len,device=q.device)
    for start in range(0,q_len,tile):
        end=min(start+tile,q_len)
        scores=torch.einsum("bhgtd,bhsd->bhgts",queries[...,start:end,:],keys)/math.sqrt(dim)
        if causal and q_len>1:
            query_positions=torch.arange(k_len-q_len+start,k_len-q_len+end,device=q.device)
            scores=scores.masked_fill(positions[None,:]>query_positions[:,None],float("-inf"))
        probs=torch.softmax(scores,dim=-1)
        result=torch.einsum("bhgts,bhsd->bhgtd",probs,values)
        output[...,start:end,:]=result.to(q.dtype)
    return output.reshape(batch,heads,q_len,dim)


def stable_static_attention(q,k,v,query_positions,key_positions):
    scores=torch.matmul(q.float(),k.float().transpose(-2,-1))/math.sqrt(q.shape[-1])
    mask=key_positions.unsqueeze(0)>query_positions.unsqueeze(-1)
    scores=scores.masked_fill(mask,float("-inf"))
    return torch.matmul(torch.softmax(scores,dim=-1),v.float()).to(q.dtype)


def stable_vectorized_gqa(queries,key,value,valid,output_dtype):
    scores=torch.einsum("bhgtd,bhsd->bhgts",queries.float(),key.float())/math.sqrt(queries.shape[-1])
    scores=scores.masked_fill(~valid[:,None,None,None,:],float("-inf"))
    output=torch.einsum("bhgts,bhsd->bhgtd",torch.softmax(scores,dim=-1),value.float())
    return output.to(output_dtype)
