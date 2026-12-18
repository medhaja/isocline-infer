"""Layout, covariance, reconstruction safeguards and native-kernel reuse."""
import os

import pytest
import torch
from torch import nn

from isocline_infer.models.int4_calibration import collect_input_moments, quantize_calibrated_int4
from isocline_infer.models.int4_gptq import (
    collect_group_hessians, convert_gptq_model, group_gram, quantize_gptq_int4,
)
from isocline_infer.models.int4_quantization import (
    Int4Linear, quantize_groupwise_int4, unpack_int4,
)
from isocline_infer.models.int4_native_model import NativeInt4Linear, prepare_int4_backend
from isocline_infer.models.mixed_quantization import PROJECTIONS

DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required"))]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("k,g", [(17,32), (64,64), (73,64), (140,128)])
def test_gram(device,k,g):
    torch.manual_seed(63)
    x = torch.randn(3, 5, k, device=device)
    gram, count = group_gram(x,g)
    assert count == 15
    groups = (k+g-1)//g
    padded = torch.nn.functional.pad(x.reshape(-1,k),(0,groups*g-k))
    expected = torch.stack([padded[:,i*g:(i+1)*g].T @ padded[:,i*g:(i+1)*g]
                            for i in range(groups)])
    torch.testing.assert_close(gram, expected, atol=2e-5, rtol=2e-5)


def score(weight, packed, scale, h, g):
    q = unpack_int4(packed).reshape(weight.shape[0],-1,g).float()
    w = torch.nn.functional.pad(weight.float(),(0,q.shape[1]*g-weight.shape[1]))
    err = w.reshape_as(q) - (q*scale.unsqueeze(-1)).to(weight.dtype).float()
    return torch.einsum("ngi,gij,ngj->ng",err,h,err).clamp_min(0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("g,k", [(32,41),(64,128),(128,137)])
def test_layout_and_no_local_regression(device,g,k):
    torch.manual_seed(11)
    w = torch.randn(11,k,device=device,dtype=torch.float32)*.3
    x = torch.randn(180,k,device=device)
    x[:,1:] += 1.8*x[:,:1]
    h,count = group_gram(x,g); h=h/count
    p,s,r = quantize_gptq_int4(w,h,g,row_chunk=4)
    groups=(k+g-1)//g
    assert p.shape==(11,groups*g//2) and p.dtype==torch.uint8
    assert s.shape==(11,groups) and s.dtype==torch.float32
    assert torch.isfinite(s).all() and (s>0).all()
    q=unpack_int4(p)
    assert (q>=-7).all() and (q<=7).all()
    assert (q[:,k:]==0).all()
    base=quantize_groupwise_int4(w,g)
    diag=quantize_calibrated_int4(w,h.diagonal(dim1=-2,dim2=-1).flatten()[:k],g)
    a=score(w,p,s,h,g)
    b=score(w,*base,h,g)
    c=score(w,*diag,h,g)
    assert (a <= torch.minimum(b,c)+2e-5).all()
    assert r["compensated_row_groups"]>0
    assert r["normalized_block_loss_after_compensation"]<r["normalized_block_loss_before_compensation"]
    assert r["total_row_groups"]==11*groups


@pytest.mark.parametrize("device", DEVICES)
def test_zero_and_rank_deficient(device):
    w=torch.zeros(5,37,device=device,dtype=torch.float16)
    h=torch.zeros(2,32,32,device=device)
    p,s,r=quantize_gptq_int4(w,h,32)
    assert (p==0).all() and (s==1).all()
    assert r["compensated_row_groups"]==0
    x=torch.ones(4,37,device=device)
    h,n=group_gram(x,32)
    w=torch.randn_like(w)
    p,s,r=quantize_gptq_int4(w,h/n,32)
    assert torch.isfinite(s).all()
    assert (unpack_int4(p)[:,37:]==0).all()


@pytest.mark.parametrize("problem", ["shape","nonfinite","negative","asymmetric","damping","row_chunk","indefinite"])
def test_reject_invalid(problem):
    w=torch.randn(2,32)
    h=torch.eye(32).unsqueeze(0)
    kw={}
    if problem=="shape": h=h[:,:,:-1]
    if problem=="nonfinite": h[0,0,0]=float("nan")
    if problem=="negative": h[0,0,0]=-1
    if problem=="asymmetric": h[0,0,1]=.5
    if problem=="damping": kw["damping"]=0
    if problem=="row_chunk": kw["row_chunk"]=0
    if problem=="indefinite": h[0,0,1]=h[0,1,0]=4
    with pytest.raises(ValueError):
        quantize_gptq_int4(w,h,32,**kw)


class SmallModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.model=nn.Module()
        self.model.layers=nn.ModuleList([nn.Module()])
        l=self.model.layers[0]
        l.self_attn=nn.Module()
        l.mlp=nn.Module()
        for path in PROJECTIONS:
            parent, leaf = path.rsplit(".",1)
            setattr(l.get_submodule(parent), leaf, nn.Linear(32,32,bias=True))
        self.other=nn.Linear(32,32)

    def forward(self,x):
        l=self.model.layers[0]
        for path in PROJECTIONS:
            x=torch.tanh(l.get_submodule(path)(x))
        return self.other(x)


@pytest.mark.parametrize("device", DEVICES)
def test_collection_and_conversion(device):
    torch.manual_seed(72)
    model=SmallModel().to(device)
    inputs=[torch.randn(3,32,device=device),torch.randn(8,32,device=device)]
    h=collect_group_hessians(model,inputs,32,row_chunk=2)
    m=collect_input_moments(model,inputs)
    assert set(h)==set(m) and len(h)==7
    for key in h:
        assert h[key].device.type=="cpu"
        torch.testing.assert_close(h[key].diagonal(dim1=-2,dim2=-1).flatten(),
                                   m[key].cpu(),atol=1e-6,rtol=1e-5)
    before=model.other.weight.data_ptr()
    r=convert_gptq_model(model,h,32,row_chunk=12)
    assert r["projections"]==7 and model.other.weight.data_ptr()==before
    assert sum(isinstance(mod,Int4Linear) for mod in model.modules())==7
    assert all(len(mod._forward_pre_hooks)==0 for mod in model.modules())
    assert torch.isfinite(model(inputs[0])).all()


def test_missing_calibration_removes_hooks():
    model=SmallModel()
    with pytest.raises(RuntimeError,match="every projection"):
        collect_group_hessians(model,[],32)
    assert all(len(mod._forward_pre_hooks)==0 for mod in model.modules())


@pytest.mark.skipif(not torch.cuda.is_available(),reason="CUDA required")
@torch.no_grad()
def test_native_and_cuda_graph():
    torch.manual_seed(17)
    linear=nn.Linear(896,896,device="cuda",dtype=torch.float16)
    calibration=torch.randn(48,896,device="cuda",dtype=torch.float16)
    h,n=group_gram(calibration,64)
    p,s,_=quantize_gptq_int4(linear.weight,h/n,64)
    ref=Int4Linear(p,s,896,64,linear.bias)
    dispatch=prepare_int4_backend("cuda",torch.float16,64,backend="adaptive",
              profile_path=os.environ.get("ISOCLINE_INFER_INT4_DISPATCH_PROFILE","int4_dispatch_sm86_g64.json"))
    native=NativeInt4Linear(ref,dispatch)
    assert p.data_ptr()==native.packed_weight.data_ptr()
    assert s.data_ptr()==native.scales.data_ptr()
    x=torch.randn(4,896,device="cuda",dtype=torch.float16)
    torch.testing.assert_close(native(x),ref(x),atol=.006,rtol=.005)
    side=torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3): native(x)
    torch.cuda.current_stream().wait_stream(side)
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        y=native(x)
    for _ in range(2):
        x.copy_(torch.randn_like(x))
        graph.replay()
        torch.testing.assert_close(y,ref(x),atol=.006,rtol=.005)
