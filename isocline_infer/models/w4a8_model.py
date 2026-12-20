"""Explicit opt-in native W4A8 caches layered over frozen smooth W8A8.

The FP16 and W8A8 buffers remain intact for all unsupported shapes and
controls. No serving flag is enabled; callers must prepare and select
a mode before building an executor. Never mutate an active graph.
"""
from collections import Counter

import torch
from torch import nn
from isocline_infer.models.w4a8_policy import GEOMETRY,MODES,select_native_variant
from isocline_infer.models.w8a8_model import (
    AdaptiveW8A8Linear,PackedW8A8GateUp,signature,
)


class PackedW4A8Cache(nn.Module):
    def __init__(self,kind,raw,inverse):
        super().__init__()
        from isocline_infer.kernels.w4a8_triton import quantize_weights
        from isocline_infer.kernels.w4a8_native import pack_weights
        if (raw.ndim!=2 or GEOMETRY.get(kind)!=(raw.shape[1],raw.shape[0])
                or raw.dtype!=torch.float16 or not raw.is_cuda or raw.requires_grad
                or inverse is None or inverse.dtype!=torch.float32
                or inverse.device!=raw.device or signature(inverse) is None):
            raise ValueError("Require measured frozen smoothed CUDA projection")
        self.kind=kind
        self.k,self.n=GEOMETRY[kind]
        self.inverse_sig=signature(inverse)
        self.mode="off"
        self.calls=Counter()
        with torch.no_grad():
            p,s=quantize_weights(raw,group_size=64,input_scale=inverse.reciprocal().contiguous())
            self.register_buffer("packed",pack_weights(p),persistent=False)
            self.register_buffer("scales",s,persistent=False)
        self.eval()

    def forward(self,x,inverse):
        variant=select_native_variant(self.kind,x.numel()//self.k,self.k,self.n,self.mode)
        if (variant is None or self.training or torch.is_grad_enabled()
                or inverse is None or signature(inverse)!=self.inverse_sig
                or not x.is_cuda or x.dtype!=torch.float16 or not x.is_contiguous()
                or x.device!=self.packed.device or x.shape[-1]!=self.k):
            return None
        from isocline_infer.kernels.w4a8_native import linear
        out=linear(x,self.packed,self.scales,group_size=64,variant=variant,inverse_scale=inverse)
        self.calls[f"{self.kind}:{x.numel()//self.k}"]+=1
        return out


def _targets(model):
    return [model.lm_head]+[l.mlp.w8a8_gate_up for l in model.model.layers]


@torch.no_grad()
def prepare_w4a8(model):
    from isocline_infer.kernels.w4a8_native import load_extension
    cfg=model.config
    if (model.training or getattr(model,"w8a8_mode",None)!="smooth_combined"
            or (cfg.hidden_size,cfg.intermediate_size,cfg.num_hidden_layers,cfg.vocab_size)!=(896,4864,24,151936)
            or len(model.model.layers)!=24
            or not isinstance(model.lm_head,AdaptiveW8A8Linear)
            or torch.cuda.get_device_capability(model.lm_head.weight.device)!=(8,6)):
        raise ValueError("Require measured smooth combined SM86 model")
    targets=_targets(model)
    if any(getattr(t,"w4a8_cache",None) is not None for t in targets):
        raise ValueError("Already prepared")
    if any(not isinstance(t,PackedW8A8GateUp) or t.fused for t in targets[1:]):
        raise ValueError("Require unfused W8A8 gate/up")
    if cfg.tie_word_embeddings and model.lm_head.weight is not model.model.embed_tokens.weight:
        raise ValueError("Tied embedding identity changed")
    load_extension()  # compile before graph capture
    prepared=[PackedW4A8Cache("head",model.lm_head.weight,model.lm_head.w8a8_inverse)]
    for layer in model.model.layers:
        mlp=layer.mlp
        raw=torch.cat((mlp.gate_proj.weight,mlp.up_proj.weight),dim=0)
        prepared.append(PackedW4A8Cache("gate_up",raw,mlp.w8a8_gate_up.w8a8_inverse))
        del raw
    # Attach only after every cache has been successfully built.
    for module,cache in zip(targets,prepared):
        module.w4a8_cache=cache
    model.w4a8_mode="off"
    return sum(c.packed.numel()*c.packed.element_size()+c.scales.numel()*c.scales.element_size()
               for c in prepared)


def activate_w4a8(model,mode):
    """Only call with no live executor or captured graph."""
    if mode not in MODES or not hasattr(model,"w4a8_mode"):
        raise ValueError("Prepare W4A8 before selecting a mode")
    caches=[t.w4a8_cache for t in _targets(model)]
    for cache in caches:
        cache.mode=mode
        cache.calls.clear()
    model.w4a8_mode=mode


def w4a8_stats(model):
    counts=Counter()
    for t in _targets(model):
        counts.update(t.w4a8_cache.calls)
    return dict(mode=model.w4a8_mode,host_calls=sum(counts.values()),calls_by_shape=dict(counts))
