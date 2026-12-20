"""Experimental SM86 native 4-bit MMA; no serving dispatch."""
from functools import lru_cache
from pathlib import Path

VARIANTS = ((4, 1), (4, 2), (4, 4), (8, 2))
REUSE_VARIANTS = ((4, 1, 2), (4, 2, 2), (4, 4, 2), (8, 1, 2), (8, 2, 2))


@lru_cache(maxsize=1)
def load_extension():
    from torch.utils.cpp_extension import load

    root = Path(__file__).resolve().parent
    return load(name="isocline_infer_w4a8_native_v3",
                sources=[str(root / "w4a8_native.cpp"), str(root / "w4a8_native.cu")],
                extra_cuda_cflags=["-O3", "--fmad=false", "-lineinfo", "-Xptxas=-v"], verbose=True)


def pack_weights(packed):
    """[N,K/2] bytes -> [N/8,K/64,32,2] 32-bit native B registers."""
    import torch
    if (packed.dtype != torch.uint8 or not packed.is_cuda or
            not packed.is_contiguous() or packed.ndim != 2):
        raise ValueError("Expected contiguous packed CUDA uint8")
    n, kb = packed.shape
    if not n or n % 8 or not kb or kb % 32 or kb > 2432:
        raise ValueError("Require N multiple of 8, K multiple of 64")
    return (packed.reshape(n//8, 8, kb//32, 2, 4, 4)
            .permute(0, 2, 1, 4, 3, 5).contiguous()
            .reshape(n//8, kb//32, 32, 8).view(torch.int32))


def linear(x, packed, scales, *, group_size=128, variant=(4, 2), inverse_scale=None):
    import torch
    from isocline_infer.kernels.w8a8_triton import quantize_activations
    if (not x.is_cuda or x.dtype != torch.float16 or not x.is_contiguous() or
            x.ndim < 1 or x.numel() == 0 or x.shape[-1] % 64 or
            not 1 <= x.numel()//x.shape[-1] <= 32 or variant not in VARIANTS + REUSE_VARIANTS):
        raise ValueError("Native W4A8 requires contiguous FP16 decode M<=32")
    if variant in REUSE_VARIANTS and x.numel()//x.shape[-1] < 17:
        raise ValueError("Weight reuse requires M>=17")
    if torch.is_grad_enabled() and x.requires_grad:
        raise RuntimeError("Inference only")
    if torch.cuda.get_device_capability(x.device) != (8, 6):
        raise ValueError("Native W4A8 requires SM86")
    if torch.cuda.is_current_stream_capturing() and not load_extension.cache_info().currsize:
        raise RuntimeError("Warm up W4A8 native extension before graph capture")
    a, sa = quantize_activations(x, inverse_scale)
    y = load_extension().gemm(a, sa, packed, scales, group_size, *variant)
    return y.reshape(*x.shape[:-1], y.shape[-1])
