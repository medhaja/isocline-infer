"""Packed signed INT4 weight-only reference (W4A16), no fused CUDA GEMM.

Symmetric per-output-channel, per-K-group scales; two signed 4-bit values
in one uint8. FP32 scales. Inference reference dequantizes to the activation
dtype before linear. Quantize only after loading the original checkpoint.
"""
import os

import torch
from torch import nn
from torch.nn import functional as F
from isocline_infer.models.quantization import QuantizationReport

_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_GROUP_SIZES = (32, 64, 128)
_PROJECTIONS = ("self_attn.q_proj","self_attn.k_proj","self_attn.v_proj",
                "self_attn.o_proj","mlp.gate_proj","mlp.up_proj","mlp.down_proj")


def validate_group_size(group_size):
    if type(group_size) is not int or group_size not in _GROUP_SIZES:
        raise ValueError("INT4 group_size must be 32, 64 or 128")
    return group_size


@torch.no_grad()
def quantize_groupwise_int4(weight, group_size=128):
    """Return (packed uint8 [N,padded_K/2], FP32 scales [N,groups]).

    Round to nearest, clamp to [-7,7], use signed two's complement nibble.
    Even K index is the low nibble; odd K index is the high nibble.
    Right-pad the final partial group with zero. All-zero groups scale=1.
    """
    validate_group_size(group_size)
    if (weight.ndim != 2 or min(weight.shape) == 0 or weight.is_meta
            or weight.dtype not in _DTYPES):
        raise ValueError("Expected a materialized nonempty floating [N,K] weight")
    n,k=weight.shape
    padded_k=((k+group_size-1)//group_size)*group_size
    w=weight.detach().float()
    if not torch.isfinite(w).all().item():
        raise ValueError("Cannot quantize non-finite weights")
    if padded_k!=k:
        w=F.pad(w,(0,padded_k-k))
    w=w.reshape(n,-1,group_size)
    max_abs=w.abs().amax(dim=-1)
    scales=torch.where(max_abs==0,torch.ones_like(max_abs),
                       (max_abs/7).clamp_min(torch.finfo(torch.float32).tiny))
    q=(w/scales.unsqueeze(-1)).round().clamp(-7,7).to(torch.int8).reshape(n,padded_k)
    low=(q[:,0::2].to(torch.int16)&15).to(torch.uint8)
    high=(q[:,1::2].to(torch.int16)&15).to(torch.uint8)
    packed=(low | (high<<4)).contiguous()
    return packed,scales.contiguous()


def unpack_int4(packed):
    """Return int8 signed values for all packed nibbles, including padding."""
    if packed.dtype!=torch.uint8 or packed.ndim!=2:
        raise ValueError("Expected uint8 packed [N,padded_K/2]")
    low=(packed&15).to(torch.int8)
    high=(packed>>4).to(torch.int8)
    q=torch.stack((low,high),dim=-1).flatten(1)
    return torch.where(q>=8,q-16,q)


class Int4Linear(nn.Module):
    """Inference reference with compressed buffers, no FP weight parameter."""
    def __init__(self, packed_weight, scales, in_features, group_size=128, bias=None):
        super().__init__()
        validate_group_size(group_size)
        if type(in_features) is not int or in_features<=0:
            raise ValueError("Invalid in_features")
        if (packed_weight.ndim!=2 or packed_weight.shape[0]<=0 or
                packed_weight.dtype!=torch.uint8 or packed_weight.is_meta):
            raise ValueError("Expected materialized uint8 packed weights")
        n=packed_weight.shape[0]
        groups=(in_features+group_size-1)//group_size
        if packed_weight.shape[1]!=groups*group_size//2:
            raise ValueError("Packed INT4 shape mismatch")
        if scales.shape!=(n,groups) or scales.dtype!=torch.float32 or scales.device!=packed_weight.device:
            raise ValueError("Expected FP32 per-group scales on weight device")
        if bias is not None and (bias.shape!=(n,) or bias.dtype not in _DTYPES
                                 or bias.device!=packed_weight.device):
            raise ValueError("Invalid bias")
        self.in_features=in_features
        self.out_features=n
        self.group_size=group_size
        self.register_buffer("packed_weight",packed_weight.detach().contiguous())
        self.register_buffer("scales",scales.detach().contiguous())
        self.register_buffer("bias",None if bias is None else bias.detach().contiguous())
        self.eval()

    @classmethod
    @torch.no_grad()
    def from_linear(cls, linear, group_size=128):
        if not isinstance(linear,nn.Linear):
            raise TypeError("Expected nn.Linear")
        packed,scales=quantize_groupwise_int4(linear.weight,group_size)
        return cls(packed,scales,linear.in_features,group_size,linear.bias)

    def dequantize(self,dtype=torch.float16):
        if dtype not in _DTYPES:
            raise ValueError("Unsupported dequantization dtype")
        if self.scales.dtype!=torch.float32:
            raise RuntimeError("INT4 scales must remain FP32; set model dtype before quantization")
        q=unpack_int4(self.packed_weight).view(self.out_features,-1,self.group_size)
        w=(q.float()*self.scales.unsqueeze(-1)).reshape(self.out_features,-1)
        return w[:,:self.in_features].to(dtype=dtype).contiguous()

    def forward(self,x):
        if x.ndim==0 or x.shape[-1]!=self.in_features:
            raise ValueError("Incorrect activation feature dimension")
        if x.dtype not in _DTYPES or x.device!=self.packed_weight.device:
            raise ValueError("Unsupported activation dtype or device")
        bias=None if self.bias is None else self.bias.to(dtype=x.dtype)
        return F.linear(x,self.dequantize(x.dtype),bias)

    def extra_repr(self):
        return (f"in_features={self.in_features}, out_features={self.out_features}, "
                f"group_size={self.group_size}, format=int4_groupwise_reference")


@torch.no_grad()
def quantize_model_int4(model,group_size=None):
    """Replace only transformer projections; preserve embedding/head/norm/cache.

    Returns projection storage statistics (unchanged bias excluded).
    If conversion fails, discard the partially converted model.
    """
    if group_size is None:
        group_size=int(os.environ.get("ISOCLINE_INFER_INT4_GROUP_SIZE","128"))
    validate_group_size(group_size)
    layers=model.model.layers
    if not len(layers):
        raise ValueError("No transformer layers to quantize")
    for layer in layers:
        for name in _PROJECTIONS:
            linear=layer.get_submodule(name)
            if not isinstance(linear,nn.Linear):
                raise TypeError(f"Expected unquantized nn.Linear at {name}")
            if linear.weight.is_meta or linear.weight.dtype not in _DTYPES:
                raise ValueError("Expected loaded floating weights")
    count=elements=before=after=0
    for layer in layers:
        for name in _PROJECTIONS:
            parent_path,leaf=name.rsplit(".",1)
            parent=layer.get_submodule(parent_path)
            linear=getattr(parent,leaf)
            packed=Int4Linear.from_linear(linear,group_size)
            count+=1
            elements+=linear.weight.numel()
            before+=linear.weight.numel()*linear.weight.element_size()
            after+=packed.packed_weight.numel()*packed.packed_weight.element_size()
            after+=packed.scales.numel()*packed.scales.element_size()
            setattr(parent,leaf,packed)
            del linear
    return QuantizationReport(count,elements,before,after)
