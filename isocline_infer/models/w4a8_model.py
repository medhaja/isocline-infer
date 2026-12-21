"""Explicit opt-in native W4A8 caches layered over frozen smooth W8A8.

The FP16 and W8A8 buffers remain intact for all unsupported shapes and
controls. No serving flag is enabled; callers must prepare and select
a mode before building an executor. Never mutate an active graph.
"""
from collections import Counter

import torch
from torch import nn
from isocline_infer.models.w4a8_policy import GEOMETRY,MODES,select_native_variant,select_g32_variant
from isocline_infer.models.w8a8_model import (
    AdaptiveW8A8Linear,PackedW8A8GateUp,signature,
)


class PackedW4A8Cache(nn.Module):
    def __init__(self,kind,raw,inverse,*,prequantized=None,group_size=64,native_g32=False):
        super().__init__()
        from isocline_infer.kernels.w4a8_triton import quantize_weights
        from isocline_infer.kernels.w4a8_native import pack_weights
        if (raw.ndim!=2 or GEOMETRY.get(kind)!=(raw.shape[1],raw.shape[0])
                or raw.dtype!=torch.float16 or not raw.is_cuda or raw.requires_grad
                or inverse is None or inverse.dtype!=torch.float32
                or inverse.device!=raw.device or signature(inverse) is None):
            raise ValueError("Require measured frozen smoothed CUDA projection")
        if group_size not in (16,32,64) or (group_size!=64 and kind!="head"):
            raise ValueError("Narrow-group reference path is head-only")
        if native_g32 and (group_size!=32 or kind!="head"):
            raise ValueError("Native G32 supports the measured head only")
        self.kind=kind
        self.group_size=group_size
        self.backend="native_g32" if native_g32 else "native" if group_size==64 else "triton_reference"
        self.k,self.n=GEOMETRY[kind]
        self.inverse_sig=signature(inverse)
        self.mode="off"
        self.calls=Counter()
        with torch.no_grad():
            if prequantized is None:
                p,s=quantize_weights(raw,group_size=group_size,input_scale=inverse.reciprocal().contiguous())
            else:
                p,s=prequantized
                if (p.shape!=(self.n,self.k//2) or p.dtype!=torch.uint8
                        or s.shape!=(self.k//group_size,self.n) or s.dtype!=torch.float32
                        or p.device!=raw.device or s.device!=raw.device
                        or not p.is_contiguous() or not s.is_contiguous()):
                    raise ValueError("Invalid calibrated W4A8 buffers")
            if native_g32:
                from isocline_infer.kernels.w4a8_g32_native import pack_weights as pack_g32
                p=pack_g32(p,s)
                s=None # FP32 scales are interleaved in packed cache.
            elif group_size==64:
                p=pack_weights(p)
            self.register_buffer("packed",p,persistent=False)
            self.register_buffer("scales",s,persistent=False)
        self.eval()

    def forward(self,x,inverse):
        selector=select_g32_variant if self.backend=="native_g32" else select_native_variant
        variant=selector(self.kind,x.numel()//self.k,self.k,self.n,self.mode)
        if (variant is None or self.training or torch.is_grad_enabled()
                or inverse is None or signature(inverse)!=self.inverse_sig
                or not x.is_cuda or x.dtype!=torch.float16 or not x.is_contiguous()
                or x.device!=self.packed.device or x.shape[-1]!=self.k):
            return None
        if self.backend=="native":
            from isocline_infer.kernels.w4a8_native import linear
            out=linear(x,self.packed,self.scales,group_size=64,variant=variant,inverse_scale=inverse)
        elif self.backend=="native_g32":
            from isocline_infer.kernels.w4a8_g32_native import linear
            out=linear(x,self.packed,variant=variant,inverse_scale=inverse)
        else:
            from isocline_infer.kernels.w4a8_triton import linear
            m=x.numel()//self.k
            tile=(16 if m<=16 else 32,64,32,4,2)
            out=linear(x,self.packed,self.scales,group_size=self.group_size,tile=tile,inverse_scale=inverse)
        self.calls[f"{self.kind}:{x.numel()//self.k}"]+=1
        return out


def _targets(model):
    return [model.lm_head]+[l.mlp.w8a8_gate_up for l in model.model.layers]


@torch.no_grad()
def prepare_w4a8(model,*,hessians=None,row_chunk=8192,group_size=64,native_g32=False,covariance_mix=1.0):
    if group_size not in (16,32,64) or (group_size==16 and hessians is not None) or (native_g32 and group_size!=32):
        raise ValueError("Unsupported group/backend/calibration combination")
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
    if group_size==64:
        from isocline_infer.kernels.w4a8_native import load_extension
        load_extension()  # compile before graph capture
    elif native_g32:
        from isocline_infer.kernels.w4a8_g32_native import load_extension
        load_extension()
    calibration={}
    expected={"head"} if group_size!=64 else {"head"}|{f"{i}.gate_up" for i in range(24)}
    if hessians is not None and set(hessians)!=expected:
        raise ValueError("Invalid Hessian projection set")
    def build(kind,key,raw,module):
        prequantized=None
        if hessians is not None:
            from isocline_infer.models.w4a8_calibration import quantize_hessian_w4
            p,s,report=quantize_hessian_w4(raw,module.w8a8_weight,module.w8a8_scales,
                                          module.w8a8_inverse,hessians[key],row_chunk=row_chunk,
                                          group_size=group_size,covariance_mix=covariance_mix)
            calibration[key]=report
            prequantized=(p,s)
            print("W4A8 CALIBRATION",key,report,flush=True)
        return PackedW4A8Cache(kind,raw,module.w8a8_inverse,prequantized=prequantized,group_size=group_size,native_g32=native_g32)
    prepared=[build("head","head",model.lm_head.weight,model.lm_head)]
    for index,layer in enumerate(model.model.layers if group_size==64 else []):
        mlp=layer.mlp
        raw=torch.cat((mlp.gate_proj.weight,mlp.up_proj.weight),dim=0)
        prepared.append(build("gate_up",f"{index}.gate_up",raw,mlp.w8a8_gate_up))
        del raw
    # Attach only after every cache has been successfully built.
    for module,cache in zip(targets,prepared):
        module.w4a8_cache=cache
    model.w4a8_mode="off"
    model.w4a8_group_size=group_size
    model.w4a8_backend="native_g32" if native_g32 else "native" if group_size==64 else "triton_reference"
    model.w4a8_calibration=calibration
    return sum(c.packed.numel()*c.packed.element_size()+(c.scales.numel()*c.scales.element_size() if c.scales is not None else 0)
               for c in prepared)


def activate_w4a8(model,mode):
    """Only call with no live executor or captured graph."""
    if mode not in MODES or not hasattr(model,"w4a8_mode"):
        raise ValueError("Prepare W4A8 before selecting a mode")
    if model.w4a8_group_size!=64 and mode not in ("off","head"):
        raise ValueError("Narrow-group preflight is head-only")
    caches=[t.w4a8_cache for t in _targets(model) if getattr(t,"w4a8_cache",None) is not None]
    for cache in caches:
        cache.mode=mode
        cache.calls.clear()
    model.w4a8_mode=mode


def w4a8_stats(model):
    counts=Counter()
    for t in _targets(model):
        if getattr(t,"w4a8_cache",None) is not None:
            counts.update(t.w4a8_cache.calls)
    return dict(mode=model.w4a8_mode,host_calls=sum(counts.values()),calls_by_shape=dict(counts),
                group_size=model.w4a8_group_size,backend=model.w4a8_backend)
