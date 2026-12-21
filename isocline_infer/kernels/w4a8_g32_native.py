"""Experimental native G32 W4A8, INT8 tensor core and M1 DP4A candidates."""
from functools import lru_cache
from pathlib import Path

WARP_TILES=((4,1),(4,2),(4,4),(8,1),(8,2))


def variants(m):
    if not 1<=m<=32:
        raise ValueError("G32 only supports 1<=M<=32")
    out=[("mma",w,n,1) for w,n in WARP_TILES]
    if m>16:
        out += [("mma",w,n,2) for w,n in WARP_TILES]
    if m==1:
        out += [("vector",w,n,1) for w,n in WARP_TILES]
    return tuple(out)


@lru_cache(maxsize=1)
def load_extension():
    from torch.utils.cpp_extension import load
    root=Path(__file__).resolve().parent
    return load(name="isocline_infer_w4a8_g32_v1",
                sources=[str(root/"w4a8_g32_native.cpp"),str(root/"w4a8_g32_native.cu")],
                extra_cuda_cflags=["-O3","--fmad=false","-lineinfo","-Xptxas=-v"],verbose=True)


def pack_weights(packed,scales):
    """[N,K/2] uint8 + [K/32,N] FP32 -> interleaved [N/8,K/32,40] INT32."""
    import torch
    if (packed.ndim!=2 or not packed.is_cuda or packed.dtype!=torch.uint8
            or not packed.is_contiguous() or not scales.is_contiguous()
            or scales.dtype!=torch.float32 or scales.device!=packed.device):
        raise ValueError("Wrong packed G32 weights")
    n,kb=packed.shape
    if min(n,kb)<=0 or n%8 or kb%16 or kb>2432 or scales.shape!=(kb//16,n):
        raise ValueError("Wrong G32 weight geometry")
    nt,kt=n//8,kb//16
    w=(packed.reshape(nt,8,kt,2,4,2).permute(0,2,1,4,3,5).contiguous()
       .reshape(nt,kt,128).view(torch.int32))
    s=scales.reshape(kt,nt,8).permute(1,0,2).contiguous().view(torch.int32)
    return torch.cat((w,s),dim=-1).contiguous()


def linear(x,packed,*,variant=("mma",4,2,1),inverse_scale=None):
    import torch
    from isocline_infer.kernels.w8a8_triton import quantize_activations
    if (not x.is_cuda or x.dtype!=torch.float16 or not x.is_contiguous()
            or x.ndim<1 or x.numel()==0 or x.shape[-1]%32
            or torch.cuda.get_device_capability(x.device)!=(8,6)):
        raise ValueError("G32 expects contiguous SM86 FP16 activations")
    m=x.numel()//x.shape[-1]
    if variant not in variants(m):
        raise ValueError("Invalid G32 variant for M")
    if torch.is_grad_enabled() and x.requires_grad:
        raise RuntimeError("Inference only")
    if torch.cuda.is_current_stream_capturing() and not load_extension.cache_info().currsize:
        raise RuntimeError("Warm up G32 before graph capture")
    a,sa=quantize_activations(x,inverse_scale)
    engine,w,n,mt=variant
    y=load_extension().gemm(a,sa,packed,w,n,mt,engine=="vector")
    return y.reshape(*x.shape[:-1],y.shape[-1])
