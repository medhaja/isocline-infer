"""WMMA multi-fragment kernel correctness and CUDA Graph capture tests."""
import pytest
import torch

from isocline_infer.kernels.int4_tensor_tiled import forward,load_extension,TILES
from isocline_infer.models.int4_quantization import Int4Linear,quantize_groupwise_int4

pytestmark=pytest.mark.skipif(not torch.cuda.is_available(),reason="CUDA required")


@pytest.fixture(scope="module",autouse=True)
def extension():
    load_extension()


def inputs(m,k,n,g,bias):
    torch.manual_seed(171)
    w=(torch.randn(n,k,device="cuda")/k**.5).half()
    p,s=quantize_groupwise_int4(w,g)
    x=torch.randn(m,k,device="cuda",dtype=torch.float16)
    b=(torch.randn(n,device="cuda")*.1).half() if bias else None
    return x,p,s,b


def reference(x,p,s,g,b):
    return Int4Linear(p,s,x.shape[-1],g,b)(x)


@pytest.mark.parametrize("tile",TILES)
@pytest.mark.parametrize("g",[32,64,128])
@pytest.mark.parametrize("k,n,bias",[
    (896,896,True),(896,128,True),(896,4864,False),
    (4864,896,False),(67,19,True)])
@pytest.mark.parametrize("m",[1,15,32,65])
@torch.no_grad()
def test_projection_parity(tile,g,k,n,bias,m):
    x,p,s,b=inputs(m,k,n,g,bias)
    y=forward(x,p,s,g,b,tile=tile)
    r=reference(x,p,s,g,b)
    assert y.shape==r.shape and y.dtype==torch.float16
    torch.testing.assert_close(y,r,atol=.006,rtol=.005)


@pytest.mark.parametrize("tile",TILES)
@pytest.mark.parametrize("m",[17,64])
@torch.no_grad()
def test_cuda_graph(tile,m):
    g=64
    x,p,s,b=inputs(m,896,128,g,True)
    static=x.clone()
    side=torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):forward(static,p,s,g,b,tile=tile)
    torch.cuda.current_stream().wait_stream(side)
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        first=forward(static,p,s,g,b,tile=tile)
        second=forward(static,p,s,g,b,tile=tile)
    for delta in (0.,.5,-.75):
        new=x+delta
        static.copy_(new)
        graph.replay()
        expected=reference(new,p,s,g,b)
        torch.testing.assert_close(first,expected,atol=.006,rtol=.005)
        torch.testing.assert_close(second,expected,atol=.006,rtol=.005)


@pytest.mark.parametrize("tile",TILES)
@torch.no_grad()
def test_rank_empty(tile):
    x,p,s,b=inputs(6,67,19,32,True)
    x=x.view(2,3,67)
    torch.testing.assert_close(forward(x,p,s,32,b,tile=tile),reference(x,p,s,32,b),
                               atol=.006,rtol=.005)
    torch.testing.assert_close(forward(x[0,0],p,s,32,b,tile=tile),
                               reference(x[0,0],p,s,32,b),atol=.006,rtol=.005)
    assert forward(x[:0],p,s,32,b,tile=tile).shape==(0,3,19)


@pytest.mark.parametrize("tile",TILES)
@pytest.mark.parametrize("which",["activation","packed","both"])
@torch.no_grad()
def test_unaligned_storage(tile,which):
    x,p,s,b=inputs(17,136,67,64,True)
    if which in ("activation","both"):
        a=torch.empty(x.numel()+1,device=x.device,dtype=x.dtype)[1:].view_as(x)
        a.copy_(x);x=a
        assert x.data_ptr()%16!=0
    if which in ("packed","both"):
        a=torch.empty(p.numel()+1,device=p.device,dtype=p.dtype)[1:].view_as(p)
        a.copy_(p);p=a
        assert p.data_ptr()%4!=0
    torch.testing.assert_close(forward(x,p,s,64,b,tile=tile),reference(x,p,s,64,b),
                               atol=.006,rtol=.005)


@pytest.mark.parametrize("tile",TILES)
@pytest.mark.parametrize("g",[32,64,128])
@torch.no_grad()
def test_signed_boundary_and_padding(tile,g):
    # One odd K tail, two scale groups, and an intentionally nonzero padded
    # high nibble. The kernel must ignore padding beyond actual K.
    k=g+1
    p=torch.full((1,g),0x77,device="cuda",dtype=torch.uint8)
    p[0,0]=0xF9
    p[0,g//2]=0x76
    s=torch.tensor([[.25,.5]],device="cuda",dtype=torch.float32)
    x=torch.zeros(1,k,device="cuda",dtype=torch.float16)
    x[0,0]=2;x[0,1]=3;x[0,g]=4
    expected=torch.tensor([[7.75]],device="cuda",dtype=torch.float16)
    torch.testing.assert_close(forward(x,p,s,g,tile=tile),expected,rtol=0,atol=0)


@pytest.mark.parametrize("tile",TILES)
@torch.no_grad()
def test_zero_bias(tile):
    x,p,s,b=inputs(37,136,129,64,True)
    p.zero_()
    torch.testing.assert_close(forward(x,p,s,64,b,tile=tile),b.expand(37,-1),rtol=0,atol=0)


@pytest.mark.parametrize("tile",TILES)
@pytest.mark.parametrize("g",[32,64,128])
@pytest.mark.parametrize("k",[72,136])
@torch.no_grad()
def test_vector_partial_tile(tile,g,k):
    x,p,s,b=inputs(37,k,129,g,True)
    assert x.data_ptr()%16==0 and p.data_ptr()%4==0
    torch.testing.assert_close(forward(x,p,s,g,b,tile=tile),reference(x,p,s,g,b),
                               atol=.006,rtol=.005)


@pytest.mark.parametrize("tile",TILES)
@torch.no_grad()
def test_gptq_packed(tile):
    from isocline_infer.models.int4_gptq import group_gram,quantize_gptq_int4
    k,n=136,67
    w=(torch.randn(n,k,device="cuda")/k**.5).half()
    z=torch.randn(40,k,device="cuda",dtype=torch.float16)
    h,count=group_gram(z,64)
    p,s,_=quantize_gptq_int4(w,h/count,64)
    x=torch.randn(33,k,device="cuda",dtype=torch.float16)
    torch.testing.assert_close(forward(x,p,s,64,tile=tile),reference(x,p,s,64,None),
                               atol=.006,rtol=.005)


@torch.no_grad()
def test_invalid_inputs():
    x,p,s,b=inputs(4,67,19,32,True)
    for args in [(x.float(),p,s,32,b),(x,p.float(),s,32,b),(x,p,s.half(),32,b),
                 (x,p,s[:-1],32,b),(x,p[:,:-1].contiguous(),s,32,b),
                 (x,p,s,32,b[:-1]),(x,p,s,32,b.cpu()),(x,p,s,48,b),
                 (x[:,::2],p,s,32,b),(x.cpu(),p,s,32,b)]:
        with pytest.raises((RuntimeError,ValueError)):forward(*args)
    for tile in ("nonsense",32,None):
        with pytest.raises(ValueError):forward(x,p,s,32,b,tile=tile)


def test_inference_only():
    x,p,s,b=inputs(1,67,19,32,False)
    with torch.enable_grad(),pytest.raises(RuntimeError,match="inference-only"):
        forward(x.requires_grad_(),p,s,32,b)
