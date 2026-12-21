"""Experimental G32 Split-K for the narrow-output long-K projection."""
from functools import lru_cache
from pathlib import Path
from isocline_infer.kernels.w4a8_g32_native import pack_weights


def variants(m,k=4864):
    if not 1<=m<=32 or k%32 or not 0<k<=4864:
        raise ValueError("Invalid G32 Split-K geometry")
    out=[]
    for s in (2,4,8,16):
        if s>k//32:
            continue
        for w in (2,4,8):
            if m==1:
                out.append(("vector",w,1,s))
            out.append(("mma",w,1,s))
            if m>16:
                out.append(("mma",w,2,s))
    return tuple(out)


@lru_cache(maxsize=1)
def load_extension():
    from torch.utils.cpp_extension import load
    root=Path(__file__).resolve().parent
    return load(name="isocline_infer_w4a8_g32_split_v1",
                sources=[str(root/"w4a8_g32_split.cpp"),str(root/"w4a8_g32_split.cu")],
                extra_cuda_cflags=["-O3","--fmad=false","-lineinfo","-Xptxas=-v"],verbose=True)


def linear(x,packed,*,variant=("mma",4,1,4),inverse_scale=None):
    import torch
    from isocline_infer.kernels.w8a8_triton import quantize_activations
    if (not x.is_cuda or x.dtype!=torch.float16 or not x.is_contiguous()
            or x.ndim<1 or x.numel()==0 or x.shape[-1]%32
            or torch.cuda.get_device_capability(x.device)!=(8,6)):
        raise ValueError("Split-K expects contiguous SM86 FP16 activations")
    m=x.numel()//x.shape[-1]
    if variant not in variants(m,x.shape[-1]):
        raise ValueError("Invalid Split-K variant")
    if torch.is_grad_enabled() and x.requires_grad:
        raise RuntimeError("Inference only")
    if torch.cuda.is_current_stream_capturing() and not load_extension.cache_info().currsize:
        raise RuntimeError("Warm up Split-K before graph capture")
    a,sa=quantize_activations(x,inverse_scale)
    engine,w,mt,s=variant
    y=load_extension().gemm(a,sa,packed,w,mt,s,engine=="vector")
    return y.reshape(*x.shape[:-1],y.shape[-1])
