"""Experimental PyTorch INT8 GEMM + fused FP32 scaling.

Preflight-only backend. No serving dispatch and no fallback after launch.
Int32 dot accumulation is exact for our K<=4864 SM86 shapes; rounding and
multiplication order match the existing W8A8 Triton epilogue.
"""
import torch
import triton
import triton.language as tl

from isocline_infer.kernels.w8a8_triton import quantize_activations


@triton.jit
def _scale_int32(A,AS,WS,Y,M:tl.constexpr,N:tl.constexpr,B:tl.constexpr):
    idx=tl.program_id(0)*B+tl.arange(0,B)
    ok=idx<M*N
    acc=tl.load(A+idx,ok,other=0).to(tl.float32)
    sa=tl.load(AS+idx//N,ok,other=0)
    sw=tl.load(WS+idx%N,ok,other=0)
    y=acc*sa*sw
    tl.store(Y+idx,y.to(tl.float16),ok)


def intmm(x,qweight,scales,*,inverse_scale=None):
    if (x.ndim<1 or not x.is_cuda or x.dtype!=torch.float16 or not x.is_contiguous()
            or qweight.ndim!=2 or qweight.dtype!=torch.int8 or not qweight.is_contiguous()
            or qweight.device!=x.device or scales.device!=x.device or scales.dtype!=torch.float32
            or not scales.is_contiguous() or scales.shape!=(qweight.shape[0],)
            or x.shape[-1]!=qweight.shape[1] or not 0<qweight.shape[1]<=4864):
        raise ValueError("Unsupported INT8 matrix geometry")
    if torch.is_grad_enabled() and x.requires_grad:
        raise RuntimeError("Inference only")
    n,k=qweight.shape
    m=x.numel()//k
    if (m<32 or m%8 or n%8 or k%8 or n==0):
        raise ValueError("Preflight int_mm requires aligned M>=32, N, K")
    if not callable(getattr(torch,"_int_mm",None)):
        raise RuntimeError("torch._int_mm unavailable")
    a,sa=quantize_activations(x,inverse_scale)
    # The B matrix is a transpose view of the existing [N,K] packed
    # weights; do not materialize an extra copy in the timed path.
    acc=torch._int_mm(a,qweight.t())
    if acc.dtype!=torch.int32 or acc.shape!=(m,n) or not acc.is_contiguous():
        raise RuntimeError("Unexpected int_mm output")
    y=torch.empty((m,n),device=x.device,dtype=torch.float16)
    _scale_int32[(triton.cdiv(m*n,512),)](acc,sa,scales,y,m,n,512,num_warps=4)
    return y.reshape(*x.shape[:-1],n)
