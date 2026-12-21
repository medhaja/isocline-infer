"""Optional small gate + native down SM86 W8A8 decode-only caches.

Keep pretrained FP16/W8 weights and state_dict unchanged. Never switch a mode
while any executor with captured graphs referencing the model is alive.
"""
from collections import Counter
import torch
from torch import nn

from isocline_infer.models.w8a8_decode_adaptive import capture_enabled
from isocline_infer.models.w8a8_decode_policy import MODES,GEOMETRY,select
from isocline_infer.models.w8a8_model import eligible,signature
from isocline_infer.kernels.w8a8_native_split import pack_weights,linear as native_linear
from isocline_infer.kernels.w8a8_triton import linear as triton_linear,packed_swiglu


class DecodeStage(nn.Module):
    def __init__(self,kind,mod,weights):
        super().__init__()
        self.kind=kind
        self.mode="off"
        self.selected_widths=None
        self.graph_only=False
        self.calls=Counter()
        n,k=mod.w8a8_weight.shape
        if GEOMETRY[kind]!=(k,n) or mod.w8a8_inverse is None:
            raise ValueError("Expected smoothed measured geometry")
        self.raw_sigs=tuple(signature(w) for w in weights)
        self.buffer_sigs=self.signatures(mod)
        if any(s is None for s in (*self.raw_sigs,*self.buffer_sigs)):
            raise ValueError("Need version-tracked weights and scales")
        self.register_buffer("packed",pack_weights(mod.w8a8_weight) if kind=="down" else None,persistent=False)
        self.eval()

    @staticmethod
    def signatures(mod):
        return tuple(signature(w) for w in (mod.w8a8_weight,mod.w8a8_scales,mod.w8a8_inverse))

    def forward(self,x,mod,weights):
        if (self.mode=="off" or (self.graph_only and not capture_enabled()) or self.training or mod.training or torch.is_grad_enabled()
                or x.ndim<1 or not x.is_cuda or x.dtype!=torch.float16 or not x.is_contiguous()):
            return None
        n,k=mod.w8a8_weight.shape
        if x.shape[-1]!=k:
            return None
        m=x.numel()//k
        if self.selected_widths is not None and m not in self.selected_widths:
            return None
        variant=select(self.kind,m,k,n,self.mode)
        if (variant is None or len(weights)!=len(self.raw_sigs) or self.signatures(mod)!=self.buffer_sigs
                or any(not eligible(x,w,s) for w,s in zip(weights,self.raw_sigs))
                or x.device!=mod.w8a8_weight.device or torch.cuda.get_device_capability(x.device)!=(8,6)):
            return None
        if self.kind=="gate_up":
            if mod.fused:
                return None
            y=packed_swiglu(triton_linear(x,mod.w8a8_weight,mod.w8a8_scales,
                                          tile=variant,inverse_scale=mod.w8a8_inverse))
        else:
            if self.packed.device!=x.device or self.packed.dtype!=torch.int32:
                return None
            y=native_linear(x,self.packed,mod.w8a8_scales,variant=variant,
                            inverse_scale=mod.w8a8_inverse)
        self.calls[f"{self.kind}:{m}"]+=1
        return y


@torch.no_grad()
def prepare(model):
    if torch.is_inference_mode_enabled() or model.training or getattr(model,"w8a8_mode",None)!="smooth_combined" or hasattr(model,"w8a8_decode_mode"):
        raise ValueError("Prepare once on version-tracked smooth combined W8A8")
    cfg=model.config
    w=model.lm_head.weight
    if ((cfg.hidden_size,cfg.intermediate_size,cfg.num_hidden_layers,cfg.vocab_size)!=(896,4864,24,151936)
            or not w.is_cuda or torch.cuda.get_device_capability(w.device)!=(8,6) or w.dtype!=torch.float16):
        raise ValueError("Only measured SM86 Qwen geometry supported")
    pending=[]
    for layer in model.model.layers:
        m=layer.mlp
        if m.w8a8_gate_up.fused or any(hasattr(mod,"w8a8_decode_cache") for mod in (m.w8a8_gate_up,m.down_proj)):
            raise ValueError("Expected unfused W8A8 control")
        pending.append((m.w8a8_gate_up,DecodeStage("gate_up",m.w8a8_gate_up,(m.gate_proj.weight,m.up_proj.weight))))
        pending.append((m.down_proj,DecodeStage("down",m.down_proj,(m.down_proj.weight,))))
    from isocline_infer.kernels.w8a8_native_split import load_extension
    load_extension()
    for mod,cache in pending:
        mod.w8a8_decode_cache=cache
    model.w8a8_decode_mode="off"
    return sum(c.packed.numel()*c.packed.element_size() for _,c in pending if c.packed is not None)


def activate(model,mode):
    if mode not in MODES or not hasattr(model,"w8a8_decode_mode"):
        raise ValueError("Invalid W8 decode experiment mode")
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Cannot change decode mode during capture")
    for layer in model.model.layers:
        for mod in (layer.mlp.w8a8_gate_up,layer.mlp.down_proj):
            cache=mod.w8a8_decode_cache
            cache.mode=mode
            cache.selected_widths=None
            cache.graph_only=False
            cache.calls.clear()
    model.w8a8_decode_graph_widths=frozenset()
    model.w8a8_decode_mode=mode


def stats(model):
    return dict(mode=model.w8a8_decode_mode,layers={
        str(i):dict(layer.mlp.w8a8_gate_up.w8a8_decode_cache.calls,
                    **layer.mlp.down_proj.w8a8_decode_cache.calls)
        for i,layer in enumerate(model.model.layers)})
