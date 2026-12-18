"""GPU integration: exact dispatch, preserved storage, and graph replay."""
import json
from pathlib import Path
import pytest
import torch
from torch import nn

from isocline_infer.models.int4_native_model import ModelInt4Dispatch,NativeInt4Linear,prepare_int4_backend
from isocline_infer.models.int4_tiled_dispatch import TiledModelInt4Dispatch
from isocline_infer.models.int4_quantization import Int4Linear

pytestmark=pytest.mark.skipif(not torch.cuda.is_available(),reason="CUDA required")
PROFILE="int4_dispatch_sm86_g64.json"
OVERLAY=Path("int4_tiled_sm86_g64_m2.json")
ROUTES=json.loads(OVERLAY.read_text(encoding="utf-8"))["routes"]

@pytest.fixture(scope="module")
def dispatches():
    from isocline_infer.kernels.int4_dispatch_profile import DispatchProfile
    p=DispatchProfile.load(PROFILE)
    base=ModelInt4Dispatch(p,"cuda")
    tiled=TiledModelInt4Dispatch(p,"cuda",overlay_path=OVERLAY,base_profile_path=PROFILE)
    return base,tiled

def test_startup_opt_in(monkeypatch):
    monkeypatch.delenv("ISOCLINE_INFER_INT4_TILED_PROFILE",raising=False)
    assert type(prepare_int4_backend("cuda",torch.float16,64,backend="adaptive",
                                      profile_path=PROFILE)) is ModelInt4Dispatch
    monkeypatch.setenv("ISOCLINE_INFER_INT4_TILED_PROFILE",str(OVERLAY))
    assert isinstance(prepare_int4_backend("cuda",torch.float16,64,backend="adaptive",
                                          profile_path=PROFILE),TiledModelInt4Dispatch)
    assert prepare_int4_backend("cpu",torch.float16,64,backend="reference") is None

@pytest.mark.parametrize("r",ROUTES,ids=[f'{r["k"]}x{r["n"]}_m{r["m"]}' for r in ROUTES])
@torch.no_grad()
def test_projection_route_and_parity(r,dispatches):
    base,tiled=dispatches
    k,n,m,b=(r[c] for c in ("k","n","m","bias"))
    torch.manual_seed(391)
    ref=Int4Linear.from_linear(nn.Linear(k,n,bias=b,device="cuda",dtype=torch.float16),64)
    orig=NativeInt4Linear(ref,base)
    opt=NativeInt4Linear(ref,tiled)
    x=torch.randn(1,m,k,device="cuda",dtype=torch.float16)
    assert tiled.backend(x,ref.packed_weight,64,ref.bias)=="tiled_"+r["tile"]
    assert base.backend(x,ref.packed_weight,64,ref.bias)==r["legacy_backend"]
    assert {k:v.data_ptr() for k,v in opt.state_dict().items()}=={k:v.data_ptr() for k,v in ref.state_dict().items()}
    expected=ref(x)
    torch.testing.assert_close(opt(x),expected,atol=.006,rtol=.005)
    torch.testing.assert_close(opt(x),orig(x),atol=.006,rtol=.005)
    # Each measured shape has at least one nearby non-profiled row count.
    odd=torch.randn(m+1,k,device="cuda",dtype=torch.float16)
    assert tiled.backend(odd,ref.packed_weight,64,ref.bias)==base.backend(odd,ref.packed_weight,64,ref.bias)

@torch.no_grad()
def test_unaligned_and_bias_fallback(dispatches):
    base,tiled=dispatches
    k,n,m=896,4864,32
    ref=Int4Linear.from_linear(nn.Linear(k,n,bias=False,device="cuda",dtype=torch.float16),64)
    x=torch.empty(m*k+1,device="cuda",dtype=torch.float16)[1:].view(m,k).normal_()
    assert x.is_contiguous() and x.data_ptr()%16!=0
    assert tiled.backend(x,ref.packed_weight,64)==base.backend(x,ref.packed_weight,64)
    aligned=x.clone()
    b=torch.zeros(n,device="cuda",dtype=torch.float16)
    assert tiled.backend(aligned,ref.packed_weight,64,b)==base.backend(aligned,ref.packed_weight,64,b)

@pytest.mark.parametrize("m",[16,32,128,256])
@torch.no_grad()
def test_graph_replay(dispatches,m):
    base,tiled=dispatches
    ref=Int4Linear.from_linear(nn.Linear(896,4864,bias=False,device="cuda",dtype=torch.float16),64)
    opt=NativeInt4Linear(ref,tiled)
    x=torch.randn(m,896,device="cuda",dtype=torch.float16)
    assert tiled.backend(x,ref.packed_weight,64).startswith("tiled_")
    side=torch.cuda.Stream();side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):opt(x)
    torch.cuda.current_stream().wait_stream(side)
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):out=opt(x)
    for _ in range(2):
        x.normal_();g.replay()
        torch.testing.assert_close(out,ref(x),atol=.006,rtol=.005)
