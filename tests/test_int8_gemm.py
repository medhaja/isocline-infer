import pytest
import torch
import torch.nn.functional as F
from isocline_infer.kernels.int8_gemm import forward, load_extension
from isocline_infer.models.quantization import quantize_per_channel_int8

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.fixture(scope="module", autouse=True)
def build():
    load_extension()


def inputs(m, k, n, bias):
    torch.manual_seed(17)
    w = torch.randn(n, k, device="cuda", dtype=torch.float32) / k**0.5
    q, s = quantize_per_channel_int8(w.half())
    x = torch.randn(m, k, device="cuda", dtype=torch.float16)
    b = torch.randn(n, device="cuda", dtype=torch.float16) * 0.1 if bias else None
    return x, q, s, b


def reference(x, q, s, b):
    return F.linear(x, (q * s[:, None]).half(), b)


@pytest.mark.parametrize("k,n", [(896,896),(896,128),(896,4864),(4864,896),(67,13),(65,65)])
@pytest.mark.parametrize("m", [1,4,15,16,17,32,64])
@pytest.mark.parametrize("bias", [False,True])
@torch.no_grad()
def test_parity(m,k,n,bias):
    x,q,s,b = inputs(m,k,n,bias)
    actual = forward(x,q,s,b)
    want = reference(x,q,s,b)
    assert actual.shape == want.shape and actual.dtype == torch.float16
    torch.testing.assert_close(actual, want, atol=0.006, rtol=0.005)


@pytest.mark.parametrize("m", [1,8,17,32])
@pytest.mark.parametrize("bias", [False,True])
@torch.no_grad()
def test_graph_replay(m,bias):
    x,q,s,b = inputs(m,896,128,bias)
    static = x.clone()
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3): forward(static,q,s,b)
    torch.cuda.current_stream().wait_stream(side)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        y = forward(static,q,s,b)
    for delta in [0.0, 0.5, -0.75]:
        new = x + delta
        static.copy_(new)
        g.replay()
        torch.testing.assert_close(y, reference(new,q,s,b), atol=0.006, rtol=0.005)


@torch.no_grad()
def test_rank_and_empty():
    x,q,s,b = inputs(6,67,13,True)
    x = x.view(2,3,67)
    torch.testing.assert_close(forward(x,q,s,b),reference(x,q,s,b),atol=.006,rtol=.005)
    assert forward(x[:0],q,s,b).shape == (0,3,13)


@torch.no_grad()
def test_unaligned_contiguous():
    x,q,s,b = inputs(4,64,13,True)
    a = torch.empty(x.numel()+1,device=x.device,dtype=x.dtype)[1:].view_as(x)
    w = torch.empty(q.numel()+1,device=q.device,dtype=q.dtype)[1:].view_as(q)
    a.copy_(x); w.copy_(q)
    assert a.is_contiguous() and w.is_contiguous()
    torch.testing.assert_close(forward(a,w,s,b),reference(a,w,s,b),atol=.006,rtol=.005)


@torch.no_grad()
def test_zero_weight_bias():
    x,q,s,b = inputs(4,67,13,True)
    q.zero_()
    torch.testing.assert_close(forward(x,q,s,b),b.expand(4,-1),atol=0,rtol=0)


@torch.no_grad()
def test_invalid_inputs():
    x,q,s,b = inputs(4,64,13,True)
    for args in [(x.float(),q,s,b),(x,q.float(),s,b),(x,q,s.half(),b),
                 (x,q,s[:-1],b),(x,q,s,b[:-1]),(x,q,s,b.cpu()),
                 (x[:,::2],q,s,b)]:
        with pytest.raises((RuntimeError,ValueError)):
            forward(*args)
