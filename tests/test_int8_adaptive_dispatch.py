import pytest
import torch
from torch import nn
from isocline_infer.kernels.int8_dispatch import choose_kernel, prepare_adaptive
from isocline_infer.models.quantization import Int8Linear


@pytest.mark.parametrize("m,k,n,name,split", [
    (1,896,896,"v1",0),(2,896,896,"v1",0),(3,896,896,"v3",8),
    (8,896,896,"v3",8),(32,896,896,"v3",4),(64,896,896,"v3",2),
    (1,896,128,"v1",0),(8,896,128,"v1",0),(16,896,128,"v3",16),
    (4,896,4864,"v3",2),(16,896,4864,"v3",2),(32,896,4864,"v2",0),
    (64,896,4864,"v3",4),(1,4864,896,"v1",0),(8,4864,896,"v3",32),
    (32,4864,896,"v3",16),(65,896,896,"reference",0),
    (1,67,13,"reference",0),(0,896,896,"reference",0),
])
def test_policy(m,k,n,name,split):
    choice=choose_kernel(m,k,n)
    assert (choice.name,choice.split_k)==(name,split)


def test_cpu_fallback():
    layer=nn.Linear(8,4)
    ref=Int8Linear.from_linear(layer)
    adaptive=Int8Linear.from_linear(layer,backend="adaptive")
    assert adaptive.int8_backend=="reference"
    x=torch.randn(3,8)
    torch.testing.assert_close(adaptive(x),ref(x),atol=0,rtol=0)
    assert set(adaptive.state_dict())==set(ref.state_dict())


def test_invalid_backend():
    with pytest.raises(ValueError,match="Unsupported INT8 backend"):
        Int8Linear.from_linear(nn.Linear(8,4),backend="typo")


@pytest.fixture(scope="module")
def gpu():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    device=torch.cuda.current_device()
    if not prepare_adaptive(device):
        pytest.skip("Measured dispatcher targets RTX 3060 Laptop GPU")
    return torch.device("cuda",device)


@pytest.mark.parametrize("k,n",[(896,896),(896,128),(896,4864),(4864,896)])
@pytest.mark.parametrize("m",[1,2,3,8,16,32,64,65])
@pytest.mark.parametrize("bias",[False,True])
@torch.no_grad()
def test_adaptive_parity(gpu,k,n,m,bias):
    torch.manual_seed(22)
    linear=nn.Linear(k,n,bias=bias,device=gpu,dtype=torch.float16)
    ref=Int8Linear.from_linear(linear)
    layer=Int8Linear.from_linear(linear,backend="adaptive")
    assert layer.int8_backend=="adaptive"
    x=torch.randn(m,k,device=gpu,dtype=torch.float16)
    torch.testing.assert_close(layer(x),ref(x),atol=.006,rtol=.005)


@pytest.mark.parametrize("m,k,n",[(1,896,896),(8,4864,896),(32,896,4864),(65,896,128)])
@torch.no_grad()
def test_adaptive_graph(gpu,m,k,n):
    torch.manual_seed(43)
    linear=nn.Linear(k,n,bias=True,device=gpu,dtype=torch.float16)
    ref=Int8Linear.from_linear(linear)
    layer=Int8Linear.from_linear(linear,backend="adaptive")
    static=torch.randn(m,k,device=gpu,dtype=torch.float16)
    side=torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):
            layer(static)
    torch.cuda.current_stream().wait_stream(side)
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out=layer(static)
    for _ in range(3):
        static.copy_(torch.randn_like(static))
        graph.replay()
        torch.testing.assert_close(out,ref(static),atol=.006,rtol=.005)


@torch.no_grad()
def test_rank_and_noncontiguous_fallback(gpu):
    linear=nn.Linear(896,128,device=gpu,dtype=torch.float16)
    ref=Int8Linear.from_linear(linear)
    layer=Int8Linear.from_linear(linear,backend="adaptive")
    for x in [torch.randn(2,3,896,device=gpu,dtype=torch.float16),
              torch.randn(896,4,device=gpu,dtype=torch.float16).T,
              torch.randn(896,device=gpu,dtype=torch.float16)]:
        torch.testing.assert_close(layer(x),ref(x),atol=.006,rtol=.005)
    empty=torch.empty(0,896,device=gpu,dtype=torch.float16)
    assert layer(empty).shape==(0,128)
