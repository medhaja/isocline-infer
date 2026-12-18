"""Shape-aware W8A16 dispatch, tuned on RTX 3060 Laptop (SM86, 30 SMs).

No compilation, timing, environment reads or GPU synchronization in forward.
The policy uses host shape metadata only, so it is compatible with fixed-shape
CUDA Graph capture. Unknown shapes and larger row counts use the reference.
"""
from bisect import bisect_left
from dataclasses import dataclass
from functools import lru_cache
import math

import torch


@dataclass(frozen=True)
class KernelChoice:
    name: str
    split_k: int = 0


REFERENCE = KernelChoice("reference")
V1 = KernelChoice("v1")
V2 = KernelChoice("v2")
def V3(splits):
    return KernelChoice("v3", splits)


# Measured row buckets. For intermediate row counts, use the next larger
# measured bucket. This interpolation is a heuristic, not measured tuning.
ROWS = (1, 2, 4, 8, 16, 32, 64)
POLICY = {
    # Q and O projections
    (896, 896): (V1,V1,V3(8),V3(8),V3(8),V3(4),V3(2)),
    # K and V projections: keep V1 at low M; M=1 results varied between runs.
    (896, 128): (V1,V1,V1,V1,V3(16),V3(16),V3(16)),
    # Gate/up projections: keep V2 at M=32, measured fastest.
    (896, 4864): (V1,V1,V3(2),V3(2),V3(2),V2,V3(4)),
    # Down projection
    (4864, 896): (V1,V1,V3(32),V3(32),V3(32),V3(16),V3(16)),
}


def choose_kernel(m: int, k: int, n: int) -> KernelChoice:
    if m <= 0 or m > ROWS[-1] or (k,n) not in POLICY:
        return REFERENCE
    return POLICY[k,n][bisect_left(ROWS,m)]


@lru_cache(maxsize=8)
def prepare_adaptive(device_index: int) -> bool:
    """Preload all native extensions before executor/graph creation.

    Restrict measured policy to the tested GPU class. Unsupported devices fall
    back to reference without compiling anything. Build errors propagate.
    """
    props = torch.cuda.get_device_properties(device_index)
    if ((props.major, props.minor, props.multi_processor_count) != (8,6,30)
            or "RTX 3060 Laptop" not in props.name):
        return False
    from isocline_infer.kernels.int8_gemv import load_extension as load_v1
    from isocline_infer.kernels.int8_gemm import load_extension as load_v2
    from isocline_infer.kernels.int8_gemm_splitk import load_extension as load_v3
    with torch.cuda.device(device_index):
        load_v1()
        load_v2()
        load_v3()
    return True


def eligible(x, qweight, scales, bias):
    return (x.is_cuda and x.dtype == torch.float16 and x.is_contiguous()
            and qweight.is_contiguous() and scales.is_contiguous()
            and qweight.dtype == torch.int8 and scales.dtype == torch.float32
            and x.device == qweight.device == scales.device
            and (bias is None or (bias.dtype == torch.float16
                                  and bias.is_contiguous()
                                  and bias.device == x.device))
            and not (torch.is_grad_enabled() and any(
                t.requires_grad for t in (x,scales,bias) if t is not None)))


def dispatch_native(x, qweight, scales, bias):
    """Return native result or None for the reference path.

    Caller must have successfully prepared this GPU before assigning adaptive
    mode. Do not fall back after an actual native failure.
    """
    if not eligible(x,qweight,scales,bias):
        return None
    m = math.prod(x.shape[:-1])
    choice = choose_kernel(m, x.shape[-1], qweight.shape[0])
    if choice.name == "reference":
        return None
    if choice.name == "v1":
        from isocline_infer.kernels.int8_gemv import forward
        return forward(x,qweight,scales,bias)
    if choice.name == "v2":
        from isocline_infer.kernels.int8_gemm import forward
        return forward(x,qweight,scales,bias)
    from isocline_infer.kernels.int8_gemm_splitk import forward
    return forward(x,qweight,scales,bias,split_k=choice.split_k)
