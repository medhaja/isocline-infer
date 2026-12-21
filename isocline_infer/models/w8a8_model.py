"""Opt-in frozen inference prototype. Retain FP16 fallback weights.

No default imports of Triton; only a dense SM86 Qwen2.5-0.5B load may enable
this experiment. Static nonpersistent caches preserve original checkpoint
keys and tied embedding. Parameter replacement/in-place updates invalidate
cache use in eager calls. Never hot-swap any weights under a captured graph.
"""
from collections import Counter
import os
import torch
from torch import nn
from isocline_infer.models.w8a8_policy import (MODES,select_tile,select_fused_gate_up_tile,
    TUNED_GEMM_FLAG,tuning_enabled,select_tuned_tile)
from isocline_infer.kernels.w8a8_triton import linear,quantize_weights,packed_swiglu
from isocline_infer.kernels.w8a8_fused_swiglu import fused_gate_up

_STATS=Counter()
_TUNED=Counter()


def reset_stats():
    _STATS.clear()
    _TUNED.clear()


def stats():
    # Host calls/captures only; CUDA Graph replays do not increment Python counters.
    return dict(_STATS)


def tuned_stats():
    return dict(enabled=tuning_enabled(os.environ.get(TUNED_GEMM_FLAG,"0")),
                host_calls=sum(_TUNED.values()),calls_by_shape=dict(_TUNED))


def _tuned_tile(kind,m,qweight,inverse,base):
    # Static dimensions only; no host readback or tuning during graph capture.
    enabled=tuning_enabled(os.environ.get(TUNED_GEMM_FLAG,"0"))
    tile=select_tuned_tile(kind,m,qweight.shape[1],qweight.shape[0],
                           enabled=enabled,smoothed=inverse is not None)
    if tile is not None and torch.cuda.get_device_capability(qweight.device)==(8,6):
        _TUNED[f"{kind}:{m}"]+=1
        return tile
    return base


def signature(w):
    try:
        return (id(w),w._version,w.device,w.dtype)
    except RuntimeError:
        # Inference tensors do not track versions. Never cache those.
        return None


def eligible(x,w,sig):
    return (sig is not None and signature(w)==sig and not torch.is_grad_enabled()
            and not w.requires_grad and x.is_cuda and x.dtype==torch.float16
            and x.device==w.device and x.is_contiguous())


class AdaptiveW8A8Linear(nn.Linear):
    def __init__(self,original,kind,input_scale=None):
        if type(original) is not nn.Linear or original.bias is not None or original.weight.requires_grad:
            raise ValueError("Expected frozen bias-free dense Linear")
        super().__init__(original.in_features,original.out_features,bias=False,
                         device="meta",dtype=original.weight.dtype)
        self.weight=original.weight
        self.kind=kind
        self.sig=signature(self.weight)
        if self.sig is None: raise ValueError("Weights must track version")
        q,s=quantize_weights(self.weight,input_scale=input_scale)
        self.register_buffer("w8a8_inverse",None if input_scale is None else input_scale.reciprocal().contiguous(),persistent=False)
        self.register_buffer("w8a8_weight",q,persistent=False)
        self.register_buffer("w8a8_scales",s,persistent=False)
        self.eval()

    def forward(self,x):
        decode=getattr(self,"w8a8_decode_cache",None)
        if decode is not None:
            y=decode(x,self,(self.weight,))
            if y is not None:
                _STATS[self.kind+"_calls"]+=1
                return y
        tile=select_tile(self.kind,x.numel()//self.in_features)
        if (tile is None or self.training or not eligible(x,self.weight,self.sig)
                or x.device!=self.w8a8_weight.device or self.w8a8_scales.dtype!=torch.float32):
            return super().forward(x)
        _STATS[self.kind+"_calls"]+=1
        cache=getattr(self,"w4a8_cache",None)
        if cache is not None:
            native=cache(x,self.w8a8_inverse)
            if native is not None:
                return native
        tile=_tuned_tile(self.kind,x.numel()//self.in_features,self.w8a8_weight,self.w8a8_inverse,tile)
        return linear(x,self.w8a8_weight,self.w8a8_scales,tile=tile,inverse_scale=self.w8a8_inverse)


class PackedW8A8GateUp(nn.Module):
    def __init__(self,gate,up,input_scale=None,*,fused=False):
        super().__init__()
        if any(type(m) is not nn.Linear or m.bias is not None or m.weight.requires_grad
               for m in (gate,up)):
            raise ValueError("Expected frozen bias-free gate/up")
        if fused and (input_scale is None or
                (gate.in_features,gate.out_features,up.in_features,up.out_features)!=(896,4864,896,4864)):
            raise ValueError("Fused gate/up requires measured smoothed Qwen projection")
        self.fused=bool(fused)
        self.gate_sig,self.up_sig=signature(gate.weight),signature(up.weight)
        if self.gate_sig is None or self.up_sig is None:
            raise ValueError("Weights must track version")
        with torch.no_grad():
            q,s=quantize_weights(torch.cat((gate.weight,up.weight),dim=0),input_scale=input_scale)
        self.register_buffer("w8a8_inverse",None if input_scale is None else input_scale.reciprocal().contiguous(),persistent=False)
        self.register_buffer("w8a8_weight",q,persistent=False)
        self.register_buffer("w8a8_scales",s,persistent=False)
        self.eval()

    def forward(self,x,gate,up):
        decode=getattr(self,"w8a8_decode_cache",None)
        if decode is not None:
            y=decode(x,self,(gate.weight,up.weight))
            if y is not None:
                _STATS["gate_up_calls"]+=1
                return y
        tile=select_tile("gate_up",x.numel()//gate.in_features)
        if (tile is None or self.training or not eligible(x,gate.weight,self.gate_sig)
                or not eligible(x,up.weight,self.up_sig) or x.device!=self.w8a8_weight.device
                or self.w8a8_scales.dtype!=torch.float32):
            return None
        _STATS["gate_up_calls"]+=1
        cache=getattr(self,"w4a8_cache",None)
        if cache is not None and not self.fused:
            native=cache(x,self.w8a8_inverse)
            if native is not None:
                return packed_swiglu(native)
        if self.fused:
            m=x.numel()//gate.in_features
            fused_tile=select_fused_gate_up_tile(m)
            if fused_tile is not None:
                _STATS["fused_gate_up_calls"]+=1
                _STATS[f"fused_gate_up_m{m}_calls"]+=1
                return fused_gate_up(x,self.w8a8_weight,self.w8a8_scales,tile=fused_tile,
                                     inverse_scale=self.w8a8_inverse)
        if not self.fused:
            tile=_tuned_tile("gate_up",x.numel()//gate.in_features,self.w8a8_weight,self.w8a8_inverse,tile)
        return packed_swiglu(linear(x,self.w8a8_weight,self.w8a8_scales,tile=tile,inverse_scale=self.w8a8_inverse))


@torch.no_grad()
def enable_w8a8(model,mode,*,smoothing=None):
    tuning_enabled(os.environ.get(TUNED_GEMM_FLAG,"0"))
    if mode not in MODES[1:]:
        raise ValueError("Unsupported W8A8 mode")
    cfg=model.config
    if (cfg.hidden_size,cfg.intermediate_size,cfg.num_hidden_layers,cfg.vocab_size)!=(896,4864,24,151936):
        raise ValueError("Only measured Qwen2.5-0.5B geometry supported")
    w=model.lm_head.weight
    if model.training or not w.is_cuda or w.dtype!=torch.float16 or torch.cuda.get_device_capability(w.device)!=(8,6):
        raise ValueError("Expected frozen FP16 SM86 model")
    smooth=mode.startswith("smooth_")
    base_mode=mode.removeprefix("smooth_")
    fused_flag=os.environ.get("ISOCLINE_INFER_W8A8_FUSED_GATE_UP","0")
    if fused_flag not in ("0","1"):
        raise ValueError("Fused gate/up must be 0 or 1")
    fused=fused_flag=="1"
    if fused and (not smooth or base_mode not in ("mlp","combined")):
        raise ValueError("Fused gate/up only supported for smoothed MLP modes")
    if smooth!=(smoothing is not None):
        raise ValueError("Smoothed modes require explicit calibrated scales")
    scales={} if smoothing is None else smoothing
    expected=({"head"} if base_mode in ("head","combined") else set())
    if base_mode in ("mlp","combined"):
        expected.update(f"{i}.{kind}" for i in range(24) for kind in ("gate_up","down"))
    if smooth and set(scales)!=expected:
        raise ValueError("Calibrated projection set mismatch")
    if base_mode in ("head","combined"):
        model.lm_head=AdaptiveW8A8Linear(model.lm_head,"head",scales.get("head"))
        if cfg.tie_word_embeddings and model.lm_head.weight is not model.model.embed_tokens.weight:
            raise RuntimeError("Tied embedding identity lost")
    if base_mode in ("mlp","combined"):
        for index,layer in enumerate(model.model.layers):
            m=layer.mlp
            m.w8a8_gate_up=PackedW8A8GateUp(m.gate_proj,m.up_proj,scales.get(f"{index}.gate_up"),fused=fused)
            m.down_proj=AdaptiveW8A8Linear(m.down_proj,"down",scales.get(f"{index}.down"))
    count=sum(b.numel()*b.element_size() for name,b in model.named_buffers()
              if name.endswith(("w8a8_weight","w8a8_scales","w8a8_inverse")))
    model.w8a8_mode=mode
    print(f"[Isocline Infer] W8A8 experimental mode: {mode}; additional_bytes={count}",flush=True)
    return count
