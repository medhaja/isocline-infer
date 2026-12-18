import pytest
import torch
from torch import nn
from torch.nn import functional as F

from isocline_infer.models.int4_quantization import (
    Int4Linear, quantize_groupwise_int4, unpack_int4, quantize_model_int4,
)


@pytest.mark.parametrize("group_size",[32,64,128])
@pytest.mark.parametrize("k",[1,33,128,129,896])
def test_quantization_bound_and_layout(group_size,k):
    torch.manual_seed(17)
    weight=torch.randn(5,k)
    p,s=quantize_groupwise_int4(weight,group_size)
    groups=(k+group_size-1)//group_size
    assert p.dtype==torch.uint8 and p.shape==(5,groups*group_size//2)
    assert s.dtype==torch.float32 and s.shape==(5,groups)
    assert p.is_contiguous() and s.is_contiguous()
    q=unpack_int4(p)
    assert q.dtype==torch.int8
    assert q.min()>=-7 and q.max()<=7
    assert torch.all(q[:,k:]==0)
    r=(q.view(5,groups,group_size).float()*s[:,:,None]).reshape(5,-1)[:,:k]
    limit=s.repeat_interleave(group_size,dim=1)[:,:k]/2
    assert torch.all((r-weight).abs()<=limit+1e-6)


def test_exact_nibble_layout():
    w=torch.tensor([[-7.,7.,-1.,1.,0.,-2.,2.,-6.]])
    p,s=quantize_groupwise_int4(w,32)
    assert s[0,0]==1
    assert p[0,:4].tolist()==[0x79,0x1F,0xE0,0xA2]
    assert torch.equal(unpack_int4(p)[0,:8],w[0].to(torch.int8))


def test_zero_group_and_partial_group():
    w=torch.zeros(2,33)
    w[1,32]=1e-8
    p,s=quantize_groupwise_int4(w,32)
    assert torch.equal(s[0],torch.ones(2))
    assert s[1,0]==1 and s[1,1]>0
    assert (unpack_int4(p)[0]==0).all()
    assert unpack_int4(p)[1,32]==7


@pytest.mark.parametrize("bad",[float("nan"),float("inf"),-float("inf")])
def test_nonfinite_rejected(bad):
    with pytest.raises(ValueError,match="non-finite"):
        quantize_groupwise_int4(torch.tensor([[bad,1.]]))


@pytest.mark.parametrize("bad",[0,31,96,256,True])
def test_invalid_group(bad):
    with pytest.raises(ValueError,match="group_size"):
        quantize_groupwise_int4(torch.ones(2,3),bad)


@pytest.mark.parametrize("dtype",[torch.float16,torch.bfloat16,torch.float32])
@pytest.mark.parametrize("shape",[(33,),(2,33),(2,3,33),(0,33)])
@pytest.mark.parametrize("has_bias",[True,False])
def test_int4_linear_reference(dtype,shape,has_bias):
    torch.manual_seed(31)
    linear=nn.Linear(33,5,bias=has_bias,dtype=dtype)
    layer=Int4Linear.from_linear(linear,32)
    x=torch.randn(shape,dtype=dtype)
    q=unpack_int4(layer.packed_weight).float().view(5,2,32)
    w=(q*layer.scales[:,:,None]).reshape(5,64)[:,:33].to(dtype).contiguous()
    expected=F.linear(x,w,linear.bias)
    torch.testing.assert_close(layer(x),expected,atol=0,rtol=0)
    assert layer(x).shape==(*shape[:-1],5)
    assert layer(x).dtype==dtype
    assert not list(layer.parameters())
    assert set(layer.state_dict())==({"packed_weight","scales","bias"} if has_bias else {"packed_weight","scales"})


def test_state_dict_roundtrip():
    linear=nn.Linear(129,5)
    a=Int4Linear.from_linear(linear,128)
    b=Int4Linear.from_linear(nn.Linear(129,5),128)
    b.load_state_dict(a.state_dict(),strict=True)
    x=torch.randn(2,129)
    torch.testing.assert_close(a(x),b(x),atol=0,rtol=0)


def test_shapes_and_scale_dtype_guard():
    layer=Int4Linear.from_linear(nn.Linear(33,5),32)
    with pytest.raises(ValueError,match="dimension"):
        layer(torch.randn(2,32))
    with pytest.raises(ValueError,match="shape"):
        Int4Linear(layer.packed_weight[:,:-1],layer.scales,33,32)
    layer.half()
    with pytest.raises(RuntimeError,match="FP32"):
        layer(torch.randn(2,33,dtype=torch.float16))


@pytest.mark.parametrize("m",[1,8,32])
@pytest.mark.parametrize("group_size",[64,128])
@torch.no_grad()
def test_cuda_graph(m,group_size):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    torch.manual_seed(71)
    linear=nn.Linear(896,128,bias=True,device="cuda",dtype=torch.float16)
    layer=Int4Linear.from_linear(linear,group_size)
    static=torch.randn(m,896,device="cuda",dtype=torch.float16)
    side=torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):
            layer(static)
    torch.cuda.current_stream().wait_stream(side)
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        y=layer(static)
    for _ in range(3):
        static.copy_(torch.randn_like(static))
        graph.replay()
        torch.testing.assert_close(y,layer(static),atol=.002,rtol=.002)
