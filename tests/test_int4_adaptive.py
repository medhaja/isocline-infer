import pytest
import torch
from isocline_infer.kernels.int4_adaptive import Int4Adaptive
from isocline_infer.kernels.int4_dispatch_profile import DispatchProfile, SHAPES, ROWS
from isocline_infer.models.int4_quantization import Int4Linear, quantize_groupwise_int4

pytestmark=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

@pytest.fixture(scope="module")
def adaptive():
    props=torch.cuda.get_device_properties(torch.cuda.current_device())
    # Explicit exercise of each route, independent of real benchmark winners.
    entries=[dict(k=k,n=n,m=m,bias=b,backend={1:"v1",2:"v2",4:"v3_s8"}.get(m,"v1"))
             for (k,n),b in SHAPES.items() for m in ROWS]
    p=DispatchProfile.from_dict(dict(schema=1,gpu=props.name,torch=torch.__version__,
                                    sm_count=props.multi_processor_count,group_size=64,entries=entries))
    return Int4Adaptive(p,"cuda")

@pytest.mark.parametrize("m,choice",[(1,"v1"),(2,"v2"),(4,"v3_s8"),(3,"v1")])
@pytest.mark.parametrize("k,n,bias",[(896,128,True),(4864,896,False)])
@torch.no_grad()
def test_dispatch_and_parity(adaptive,m,choice,k,n,bias):
    torch.manual_seed(23)
    w=(torch.randn(n,k,device="cuda")/k**.5).half()
    p,s=quantize_groupwise_int4(w,64)
    b=torch.randn(n,device="cuda",dtype=torch.float16)*.1 if bias else None
    x=torch.randn(m,k,device="cuda",dtype=torch.float16)
    assert adaptive.backend(x,p,64,b)==choice
    ref=Int4Linear(p,s,k,64,b)
    torch.testing.assert_close(adaptive(x,p,s,64,b),ref(x),atol=.006,rtol=.005)

@pytest.mark.parametrize("m",[1,2,4,3])
@torch.no_grad()
def test_graph(adaptive,m):
    k,n=4864,896
    w=(torch.randn(n,k,device="cuda")/k**.5).half()
    p,s=quantize_groupwise_int4(w,64)
    x=torch.randn(m,k,device="cuda",dtype=torch.float16)
    ref=Int4Linear(p,s,k,64,None)
    static=x.clone()
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3): adaptive(static,p,s,64)
    torch.cuda.current_stream().wait_stream(stream)
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        y=adaptive(static,p,s,64)
        y2=adaptive(static,p,s,64)
    for delta in (0.,.5,-.75):
        static.copy_(x+delta)
        g.replay()
        expected=ref(static)
        torch.testing.assert_close(y,expected,atol=.006,rtol=.005)
        torch.testing.assert_close(y2,expected,atol=.006,rtol=.005)
