"""Native exact W8A8 SM86 experimental GEMM with fused fragment producer."""
from functools import lru_cache
from pathlib import Path


def variants(m,k=4864):
    if not 1<=m<=32 or not 0<k<=4864 or k%16:
        raise ValueError("Unsupported geometry")
    return tuple((e,w,mt,s)
        for s in (1,2,4,8,16) if s<=k//16
        for w in (2,4,8)
        for e,mt in ([("mma",1)]+([("mma",2)] if m>16 else [])+
                     ([("vector",1)] if m==1 else [])))


@lru_cache(maxsize=1)
def load_extension():
    from torch.utils.cpp_extension import load
    p=Path(__file__).resolve().parent
    return load(name="isocline_infer_w8a8_native_split_v1",
                sources=[str(p/"w8a8_native_split.cpp"),str(p/"w8a8_native_split.cu")],
                extra_cuda_cflags=["-O3","--fmad=false","-lineinfo","-Xptxas=-v"],verbose=True)


def pack_weights(w):
    """INT8 [N,K] -> [N/8,K/16,32] int32 MMA B fragments."""
    import torch
    if (not w.is_cuda or not w.is_contiguous() or w.dim()!=2 or w.dtype!=torch.int8
            or w.shape[0]%8 or w.shape[1]%16 or not 0<w.shape[0]<=9728 or not 0<w.shape[1]<=4864):
        raise ValueError("Unexpected W8 weight geometry")
    n,k=w.shape
    return w.reshape(n//8,8,k//16,16).permute(0,2,1,3).contiguous().view(torch.int32).reshape(n//8,k//16,32)


def linear(x,w,sw,*,variant,inverse_scale=None):
    import torch
    from isocline_infer.kernels.w8a8_fragment_quant import quantize_fragments
    from isocline_infer.kernels.w8a8_triton import quantize_activations
    if (not x.is_cuda or x.dtype!=torch.float16 or not x.is_contiguous()
            or x.ndim<1 or x.numel()==0 or x.shape[-1]%16
            or torch.cuda.get_device_capability(x.device)!=(8,6)):
        raise ValueError("Expected contiguous SM86 FP16 activations")
    k=x.shape[-1]
    m=x.numel()//k
    if variant not in variants(m,k):
        raise ValueError("Invalid native W8 variant")
    if torch.is_grad_enabled() and x.requires_grad:
        raise RuntimeError("Inference only")
    if torch.cuda.is_current_stream_capturing() and not load_extension.cache_info().currsize:
        raise RuntimeError("Warm up native W8 before capture")
    e,warps,mt,s=variant
    if e=="vector":
        a,sa=quantize_activations(x,inverse_scale)
    else:
        a,sa=quantize_fragments(x,inverse_scale)
    y=load_extension().gemm(a,sa,w,sw,m,k,warps,mt,s,e=="vector")
    return y.reshape(*x.shape[:-1],y.shape[-1])
