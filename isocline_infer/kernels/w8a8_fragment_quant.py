"""Bit-exact dynamic INT8 quantization, directly writing A MMA fragments.

Each program owns one row (including explicit zero padding rows). The
byte stores are disjoint by (M16 tile, K16 tile, lane, register, byte).
The quantization arithmetic matches the existing row quantizer unchanged.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _quantize_pack(X,Q,S,INV,M,K:tl.constexpr,B:tl.constexpr,SMOOTH:tl.constexpr):
    r=tl.program_id(0)
    k=tl.arange(0,B)
    a=tl.load(X+r*K+k,(r<M)&(k<K),other=0).to(tl.float32)
    if SMOOTH:
        a=a*tl.load(INV+k,k<K,other=1.0)
    maximum=tl.max(tl.abs(a),axis=0)
    scale=tl.where(maximum==0,1.0,tl.div_rn(maximum,127.0))
    v=tl.div_rn(a,scale)
    f=tl.floor(v)
    frac=v-f
    plus=(frac>0.5)|((frac==0.5)&((f.to(tl.int32)&1)!=0))
    q=tl.minimum(tl.maximum(f+plus.to(tl.float32),-127.0),127.0).to(tl.int8)
    lane=(r%8)*4+(k%16)//4
    addr=((((r//16*(K//16)+k//16)*32+lane)*2+(r%16)//8)*4+k%4)
    tl.store(Q+addr,q,k<K)
    tl.store(S+r,scale,r<M)


def quantize_fragments(x,inverse_scale=None):
    if (not x.is_cuda or not x.is_contiguous() or x.dtype!=torch.float16
            or x.ndim<1 or x.numel()==0 or x.shape[-1]%16 or not 0<x.shape[-1]<=4864):
        raise ValueError("Invalid fragment quantization input")
    k=x.shape[-1]
    m=x.numel()//k
    if not 1<=m<=32:
        raise ValueError("Only M<=32 supported")
    if inverse_scale is not None and (inverse_scale.shape!=(k,) or inverse_scale.dtype!=torch.float32
            or inverse_scale.device!=x.device or not inverse_scale.is_contiguous()):
        raise ValueError("Invalid inverse activation scale")
    q=torch.empty(((m+15)//16,k//16,32,2),device=x.device,dtype=torch.int32)
    sa=torch.empty((m,),device=x.device,dtype=torch.float32)
    block=triton.next_power_of_2(k)
    # Pass an int8 view of packed storage to the kernel for exact byte writes.
    _quantize_pack[(((m+15)//16)*16,)](x,q.view(torch.int8),sa,
        inverse_scale if inverse_scale is not None else sa,m,k,block,inverse_scale is not None,
        num_warps=4 if block<=4096 else 8)
    return q,sa
