import pytest
import torch
import torch.nn.functional as F

from isocline_infer.kernels.int4_gemm_splitk import forward, load_extension
from isocline_infer.models.int4_quantization import Int4Linear, quantize_groupwise_int4

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.fixture(scope="module", autouse=True)
def build():
    load_extension()


def inputs(m, k, n, g, bias):
    torch.manual_seed(17)
    w = (torch.randn(n,k,device="cuda") / k**0.5).half()
    p,s = quantize_groupwise_int4(w,g)
    x = torch.randn(m,k,device="cuda",dtype=torch.float16)
    b = (torch.randn(n,device="cuda") * .1).half() if bias else None
    return x,p,s,b


def reference(x,p,s,g,b):
    return Int4Linear(p,s,x.shape[-1],g,b)(x)


@pytest.mark.parametrize("k,n", [(896,896),(896,128),(896,4864),(4864,896),(67,13)])
@pytest.mark.parametrize("m", [1,4,15,16,33,64])
@pytest.mark.parametrize("g", [32,64,128])
@pytest.mark.parametrize("bias", [False,True])
@torch.no_grad()
def test_parity(m,k,n,g,bias):
    x,p,s,b = inputs(m,k,n,g,bias)
    y = forward(x,p,s,g,b)
    r = reference(x,p,s,g,b)
    assert y.shape == r.shape and y.dtype == torch.float16
    torch.testing.assert_close(y,r,atol=.006,rtol=.005)


@pytest.mark.parametrize("m", [1,8,32])
@pytest.mark.parametrize("g", [32,64,128])
@pytest.mark.parametrize("bias", [False,True])
@torch.no_grad()
def test_graph_replay(m,g,bias):
    x,p,s,b = inputs(m,896,128,g,bias)
    static = x.clone()
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):
            forward(static,p,s,g,b)
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        y = forward(static,p,s,g,b)
    for delta in (0.,.5,-.75):
        new = x + delta
        static.copy_(new)
        graph.replay()
        torch.testing.assert_close(y,reference(new,p,s,g,b),atol=.006,rtol=.005)


@torch.no_grad()
def test_rank_and_empty():
    x,p,s,b = inputs(6,67,13,32,True)
    x = x.view(2,3,67)
    torch.testing.assert_close(forward(x,p,s,32,b),reference(x,p,s,32,b),atol=.006,rtol=.005)
    torch.testing.assert_close(forward(x[0,0],p,s,32,b),reference(x[0,0],p,s,32,b),atol=.006,rtol=.005)
    assert forward(x[:0],p,s,32,b).shape == (0,3,13)


@torch.no_grad()
def test_unaligned_activation():
    x,p,s,b = inputs(4,64,13,32,True)
    a = torch.empty(x.numel()+1,device=x.device,dtype=x.dtype)[1:].view_as(x)
    a.copy_(x)
    assert a.is_contiguous() and a.data_ptr() % 4 != 0
    torch.testing.assert_close(forward(a,p,s,32,b),reference(a,p,s,32,b),atol=.006,rtol=.005)


@torch.no_grad()
def test_zero_weights_bias():
    x,p,s,b = inputs(4,67,13,32,True)
    p.zero_()
    torch.testing.assert_close(forward(x,p,s,32,b),b.expand(4,-1),atol=0,rtol=0)


@torch.no_grad()
def test_signed_codes_group_boundary_and_tail():
    # Explicit negative nibble, different scales on adjacent groups;
    # nonzero padded high nibble must be ignored when K is odd.
    p = torch.full((1,32),0x77,device="cuda",dtype=torch.uint8)
    p[0,0] = 0xF9
    p[0,16] = 0x76
    s = torch.tensor([[.25,.5]],device="cuda",dtype=torch.float32)
    x = torch.zeros(1,33,device="cuda",dtype=torch.float16)
    x[0,0] = 2
    x[0,1] = 3
    x[0,32] = 4
    # -7*.25*2 + -1*.25*3 + 6*.5*4 = 7.75.
    torch.testing.assert_close(forward(x,p,s,32),torch.tensor([[7.75]],device="cuda",dtype=torch.float16),atol=0,rtol=0)


@torch.no_grad()
def test_invalid_inputs():
    x,p,s,b = inputs(4,67,13,32,True)
    cases = [(x.float(),p,s,32,b),(x,p.float(),s,32,b),(x,p,s.half(),32,b),
             (x,p,s[:-1],32,b),(x,p[:,:-1].contiguous(),s,32,b),
             (x,p,s,32,b[:-1]),(x,p,s,32,b.cpu()),(x,p,s,48,b),
             (x[:,::2],p,s,32,b),(x.cpu(),p,s,32,b)]
    for args in cases:
        with pytest.raises((RuntimeError,ValueError)):
            forward(*args)


def test_inference_only():
    x,p,s,b = inputs(1,67,13,32,False)
    with torch.enable_grad(), pytest.raises(RuntimeError,match="inference-only"):
        forward(x.requires_grad_(),p,s,32,b)


@torch.no_grad()
def test_calibrated_format():
    from isocline_infer.models.int4_calibration import quantize_calibrated_int4
    w = (torch.randn(17,129,device="cuda") / 129**.5).half()
    imp = torch.rand(129,device="cuda")
    p,s = quantize_calibrated_int4(w,imp,64)
    x = torch.randn(4,129,device="cuda",dtype=torch.float16)
    torch.testing.assert_close(forward(x,p,s,64),reference(x,p,s,64,None),atol=.006,rtol=.005)


@pytest.mark.parametrize("k", [68,132])
@pytest.mark.parametrize("g", [32,64,128])
@torch.no_grad()
def test_vectorized_partial_tile(k,g):
    x,p,s,b = inputs(17,k,19,g,True)
    assert x.data_ptr() % 4 == 0
    torch.testing.assert_close(forward(x,p,s,g,b),reference(x,p,s,g,b),atol=.006,rtol=.005)


@pytest.mark.parametrize("split_k", [1,2,4,8,16,32])
@pytest.mark.parametrize("g", [32,64,128])
@pytest.mark.parametrize("m,k,n,bias", [
    (4,4864,896,True), (17,896,128,False), (3,131,67,True),
    (2,64,13,False), (32,896,4864,False),
])
@torch.no_grad()
def test_explicit_split(m,k,n,bias,g,split_k):
    x,p,s,b=inputs(m,k,n,g,bias)
    torch.testing.assert_close(forward(x,p,s,g,b,split_k=split_k),
                               reference(x,p,s,g,b),atol=.006,rtol=.005)


@pytest.mark.parametrize("split_k", [2,8,16,32])
@pytest.mark.parametrize("g", [32,64,128])
@pytest.mark.parametrize("m", [1,17])
@torch.no_grad()
def test_graph_split_down_projection(m,g,split_k):
    x,p,s,b=inputs(m,4864,896,g,True)
    static=x.clone()
    side=torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):
            forward(static,p,s,g,b,split_k=split_k)
    torch.cuda.current_stream().wait_stream(side)
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        first=forward(static,p,s,g,b,split_k=split_k)
        second=forward(static,p,s,g,b,split_k=split_k)
    for delta in (0.,.5,-.75):
        new=x+delta
        static.copy_(new)
        graph.replay()
        expected=reference(new,p,s,g,b)
        torch.testing.assert_close(first,expected,atol=.006,rtol=.005)
        torch.testing.assert_close(second,expected,atol=.006,rtol=.005)


@torch.no_grad()
def test_split_bias_once():
    x,p,s,b=inputs(5,4864,896,64,True)
    p.zero_()
    for split_k in (1,2,8,32):
        torch.testing.assert_close(forward(x,p,s,64,b,split_k=split_k),
                                   b.expand(5,-1),atol=0,rtol=0)


@torch.no_grad()
def test_split_unaligned():
    x,p,s,b=inputs(17,132,67,64,True)
    xa=torch.empty(x.numel()+1,device=x.device,dtype=x.dtype)[1:].view_as(x)
    pa=torch.empty(p.numel()+1,device=p.device,dtype=p.dtype)[1:].view_as(p)
    xa.copy_(x); pa.copy_(p)
    torch.testing.assert_close(forward(xa,pa,s,64,b,split_k=2),
                               reference(x,p,s,64,b),atol=.006,rtol=.005)


@torch.no_grad()
def test_invalid_split():
    x,p,s,b=inputs(4,64,13,64,True)
    for split_k in (-1,33,2.5,True):
        with pytest.raises(ValueError):
            forward(x,p,s,64,b,split_k=split_k)


@torch.no_grad()
def test_split_workspace_limit():
    x=torch.empty(1024,2048,device="cuda",dtype=torch.float16)
    p=torch.empty(1024,1024,device="cuda",dtype=torch.uint8)
    s=torch.ones(1024,32,device="cuda",dtype=torch.float32)
    with pytest.raises(RuntimeError,match="workspace exceeds"):
        forward(x,p,s,64,split_k=32)
