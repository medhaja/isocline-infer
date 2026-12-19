"""Experimental SM86 W8A8 GEMM, dynamic per-row A, per-output-channel W.

Triton is optional and NOT imported by the normal model or server.
GEMM uses signed INT8 dot -> INT32 accumulators -> FP32 scales/bias -> FP16.
No INT32 or expanded FP16 weight matrix is materialized by the GEMM.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _quantize_rows(X,Q,S,INV,K:tl.constexpr,B:tl.constexpr,SMOOTH:tl.constexpr):
    r=tl.program_id(0)
    k=tl.arange(0,B)
    a=tl.load(X+r*K+k,k<K,other=0).to(tl.float32)
    if SMOOTH:
        a=a*tl.load(INV+k,k<K,other=1.0)
    maximum=tl.max(tl.abs(a),axis=0)
    scale=tl.where(maximum==0,1.0,tl.div_rn(maximum,127.0))
    v=tl.div_rn(a,scale)
    # Round to nearest, ties to even, matching torch.round.
    f=tl.floor(v)
    frac=v-f
    plus=(frac>0.5)|((frac==0.5)&((f.to(tl.int32)&1)!=0))
    q=tl.minimum(tl.maximum(f+plus.to(tl.float32),-127.0),127.0).to(tl.int8)
    tl.store(Q+r*K+k,q,k<K)
    tl.store(S+r,scale)


@triton.jit
def _gemm(A,W,AS,WS,BIAS,Y,M,N,K:tl.constexpr,
          BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr,
          GROUP_M:tl.constexpr,HAS_BIAS:tl.constexpr):
    pid=tl.program_id(0)
    pm=tl.cdiv(M,BM)
    pn=tl.cdiv(N,BN)
    group_size=GROUP_M*pn
    group=pid//group_size
    first=group*GROUP_M
    size=tl.minimum(pm-first,GROUP_M)
    im=first+(pid%group_size)%size
    jn=(pid%group_size)//size
    m=im*BM+tl.arange(0,BM)
    n=jn*BN+tl.arange(0,BN)
    kk=tl.arange(0,BK)
    acc=tl.full((BM,BN),0,tl.int32)
    for i in range(tl.cdiv(K,BK)):
        k=i*BK+kk
        a=tl.load(A+m[:,None]*K+k[None,:],
                  (m[:,None]<M)&(k[None,:]<K),other=0)
        # W is [N,K] row-major; load its logical transpose.
        w=tl.load(W+n[None,:]*K+k[:,None],
                  (n[None,:]<N)&(k[:,None]<K),other=0)
        acc=tl.dot(a,w,acc)
    sa=tl.load(AS+m,m<M,other=0)
    sw=tl.load(WS+n,n<N,other=0)
    y=acc.to(tl.float32)*sa[:,None]*sw[None,:]
    if HAS_BIAS:
        bias=tl.load(BIAS+n,n<N,other=0).to(tl.float32)
        y=y+bias[None,:]
    tl.store(Y+m[:,None]*N+n[None,:],y.to(tl.float16),
             (m[:,None]<M)&(n[None,:]<N))


def quantize_activations(x,inverse_scale=None):
    if (not x.is_cuda or x.dtype!=torch.float16 or x.ndim<1
            or not x.is_contiguous() or not 0<x.shape[-1]<=32768 or x.numel()==0):
        raise ValueError("Expected nonempty contiguous CUDA FP16 activations with bounded K")
    k=x.shape[-1]
    m=x.numel()//k
    q=torch.empty((m,k),device=x.device,dtype=torch.int8)
    s=torch.empty((m,),device=x.device,dtype=torch.float32)
    block=triton.next_power_of_2(k)
    if inverse_scale is not None and (inverse_scale.shape!=(k,) or inverse_scale.dtype!=torch.float32
            or inverse_scale.device!=x.device or not inverse_scale.is_contiguous()):
        raise ValueError("Invalid FP32 inverse activation scale")
    _quantize_rows[(m,)](x,q,s,inverse_scale if inverse_scale is not None else s,
                        k,block,inverse_scale is not None,num_warps=4 if block<=4096 else 8)
    return q,s


@torch.no_grad()
def quantize_weights(weight,chunk_rows=4096,input_scale=None):
    """Bound temporary FP32 quantization workspace, including huge LM heads."""
    from isocline_infer.models.quantization import quantize_per_channel_int8
    if weight.ndim!=2 or min(weight.shape)<=0 or chunk_rows<=0:
        raise ValueError("Invalid weight or chunk size")
    n,k=weight.shape
    if input_scale is not None and (input_scale.shape!=(k,) or input_scale.dtype!=torch.float32
            or input_scale.device!=weight.device or not bool((torch.isfinite(input_scale)&(input_scale>0)).all().item())):
        raise ValueError("Invalid positive FP32 input scale")
    q=torch.empty((n,k),device=weight.device,dtype=torch.int8)
    s=torch.empty((n,),device=weight.device,dtype=torch.float32)
    for start in range(0,n,chunk_rows):
        end=min(start+chunk_rows,n)
        block=weight[start:end] if input_scale is None else weight[start:end].float()*input_scale[None,:]
        a,b=quantize_per_channel_int8(block)
        q[start:end].copy_(a)
        s[start:end].copy_(b)
    return q,s


def linear(x,qweight,scales,bias=None,*,tile=(32,64,64,4,3),return_kernel=False,inverse_scale=None):
    """Inference-only, caller selects a tested fixed tile before capture.

    Input must be finite. Weight quantization and compilation are startup
    work. No fallback/dequantization or dynamic autotuning in this path.
    """
    if torch.is_grad_enabled() and x.requires_grad:
        raise RuntimeError("Inference-only kernel")
    if (qweight.ndim!=2 or not qweight.is_cuda or qweight.dtype!=torch.int8
            or not qweight.is_contiguous() or scales.dtype!=torch.float32
            or scales.shape!=(qweight.shape[0],) or not scales.is_contiguous()
            or qweight.device!=x.device or scales.device!=x.device
            or x.ndim<1 or qweight.shape[1]!=x.shape[-1]
            or min(qweight.shape)<=0):
        raise ValueError("Incompatible activation, weights or scales")
    n,k=qweight.shape
    if bias is not None and (bias.shape!=(n,) or not bias.is_contiguous()
                              or bias.dtype!=torch.float16 or bias.device!=x.device):
        raise ValueError("Expected contiguous FP16 bias")
    bm,bn,bk,warps,stages=tile
    if (bm not in (16,32,64) or bn not in (32,64,128)
            or bk not in (32,64,128) or warps not in (4,8) or stages not in (2,3)):
        raise ValueError("Untested tile geometry")
    a,sa=quantize_activations(x,inverse_scale)
    m=a.shape[0]
    out=torch.empty((m,n),device=x.device,dtype=torch.float16)
    handle=_gemm[(triton.cdiv(m,bm)*triton.cdiv(n,bn),)](
        a,qweight,sa,scales,bias if bias is not None else scales,out,m,n,k,
        bm,bn,bk,8,bias is not None,num_warps=warps,num_stages=stages)
    y=out.reshape(*x.shape[:-1],n)
    return (y,handle) if return_kernel else y


@triton.jit
def _packed_swiglu(X,Y,M,I:tl.constexpr,B:tl.constexpr):
    idx=tl.program_id(0)*B+tl.arange(0,B)
    r=idx//I
    c=idx%I
    g=tl.load(X+r*(2*I)+c,r<M,other=0).to(tl.float32)
    u=tl.load(X+r*(2*I)+I+c,r<M,other=0).to(tl.float32)
    # Preserve the intermediate FP16 SiLU rounding of native SwiGLU.
    a=(g/(1.0+tl.exp(-g))).to(tl.float16).to(tl.float32)
    tl.store(Y+idx,(a*u).to(tl.float16),r<M)


def packed_swiglu(packed):
    if (not packed.is_cuda or packed.dtype!=torch.float16 or not packed.is_contiguous()
            or packed.ndim<1 or packed.shape[-1]%2 or packed.numel()==0):
        raise ValueError("Expected contiguous packed CUDA FP16 gate/up")
    i=packed.shape[-1]//2
    m=packed.numel()//(2*i)
    y=torch.empty((*packed.shape[:-1],i),device=packed.device,dtype=torch.float16)
    _packed_swiglu[(triton.cdiv(m*i,256),)](packed,y,m,i,256,num_warps=4)
    return y
