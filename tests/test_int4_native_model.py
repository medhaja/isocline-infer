"""Actual loader, wrapped projection parity and graph-replay integration."""
import os
from pathlib import Path
from types import SimpleNamespace
import pytest
import torch
from torch import nn
from safetensors.torch import save_file

from isocline_infer.models import weight_loader
from isocline_infer.models.int4_quantization import Int4Linear
from isocline_infer.models.quantization import Int8Linear
from isocline_infer.models.int4_native_model import (
    NativeInt4Linear, prepare_int4_backend, enable_native_model_int4,
)
from isocline_infer.kernels.int4_dispatch_profile import DispatchProfile

CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
PROFILE_PATH = os.environ.get("ISOCLINE_INFER_INT4_DISPATCH_PROFILE","int4_dispatch_sm86_g64.json")


class TinyQwen(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(32,8)
        self.model.layers = nn.ModuleList()
        for _ in range(2):
            l=nn.Module()
            l.self_attn=nn.Module()
            for name,out,bias in (("q_proj",8,True),("k_proj",4,True),
                                  ("v_proj",4,True),("o_proj",8,False)):
                setattr(l.self_attn,name,nn.Linear(8,out,bias=bias))
            l.mlp=nn.Module()
            l.mlp.gate_proj=nn.Linear(8,16,bias=False)
            l.mlp.up_proj=nn.Linear(8,16,bias=False)
            l.mlp.down_proj=nn.Linear(16,8,bias=False)
            l.norm=nn.LayerNorm(8)
            self.model.layers.append(l)
        self.lm_head=nn.Linear(8,32,bias=False)
        self.tie_weights()
    def tie_weights(self):
        self.lm_head.weight=self.model.embed_tokens.weight


@pytest.fixture
def checkpoint(tmp_path,monkeypatch):
    cfg=SimpleNamespace(tie_word_embeddings=True)
    m=TinyQwen(cfg)
    state={name:t.detach().clone() for name,t in m.state_dict().items()
           if name!="lm_head.weight"}
    save_file(state,str(tmp_path/"model.safetensors"))
    monkeypatch.setattr(weight_loader,"ModelConfig",SimpleNamespace(from_pretrained=lambda _:cfg))
    monkeypatch.setattr(weight_loader,"QwenForCausalLM",TinyQwen)
    monkeypatch.setenv("ISOCLINE_INFER_INT4_GROUP_SIZE","64")
    monkeypatch.setenv("ISOCLINE_INFER_INT8_BACKEND","reference")
    monkeypatch.setenv("ISOCLINE_INFER_INT4_DISPATCH_PROFILE",PROFILE_PATH)
    return tmp_path


@pytest.mark.parametrize("mode,n4,n8",[("fp16",0,0),("int8",0,14),("int4",14,0)])
def test_reference_modes(checkpoint,monkeypatch,mode,n4,n8):
    monkeypatch.setenv("ISOCLINE_INFER_INT4_BACKEND","reference" if mode=="int4" else "invalid")
    model=weight_loader.load_model(checkpoint,device="cpu",dtype=torch.float16,
                                   weight_quantization=mode)
    assert sum(isinstance(m,Int4Linear) for m in model.modules())==n4
    assert sum(isinstance(m,Int8Linear) for m in model.modules())==n8
    assert not any(isinstance(m,NativeInt4Linear) for m in model.modules())
    assert model.lm_head.weight is model.model.embed_tokens.weight


@pytest.mark.parametrize("backend",["invalid","adaptive"])
def test_reject_unsupported_cpu(checkpoint,monkeypatch,backend):
    monkeypatch.setenv("ISOCLINE_INFER_INT4_BACKEND",backend)
    with pytest.raises(ValueError,match="INT4"):
        weight_loader.load_model(checkpoint,device="cpu",weight_quantization="int4")


@pytest.fixture(scope="module")
def dispatch():
    return prepare_int4_backend("cuda",torch.float16,64,backend="adaptive",
                                profile_path=PROFILE_PATH)


@CUDA
@torch.no_grad()
def test_real_loader_adaptive(checkpoint, monkeypatch):
    monkeypatch.setenv("ISOCLINE_INFER_INT4_BACKEND","reference")
    ref=weight_loader.load_model(checkpoint,device="cuda",weight_quantization="int4")
    monkeypatch.setenv("ISOCLINE_INFER_INT4_BACKEND","adaptive")
    native=weight_loader.load_model(checkpoint,device="cuda",weight_quantization="int4")
    assert sum(isinstance(m,NativeInt4Linear) for m in native.modules())==14
    assert ref.state_dict().keys()==native.state_dict().keys()
    for key,t in ref.state_dict().items():
        assert torch.equal(t,native.state_dict()[key]),key
    assert native.lm_head.weight is native.model.embed_tokens.weight
    assert native.model.layers[0].norm.weight.dtype==torch.float16
    x=torch.randn(3,8,device="cuda",dtype=torch.float16)
    torch.testing.assert_close(native.model.layers[0].self_attn.q_proj(x),
                               ref.model.layers[0].self_attn.q_proj(x),atol=.006,rtol=.005)


@CUDA
@torch.no_grad()
def test_mixed_upgrade_reuses_packed_storage(dispatch):
    model=TinyQwen(SimpleNamespace(tie_word_embeddings=True)).to(device="cuda",dtype=torch.float16)
    layer=model.model.layers[0]
    orig=Int4Linear.from_linear(layer.self_attn.q_proj,64)
    layer.self_attn.q_proj=orig
    untouched=layer.self_attn.o_proj
    ptrs={k:v.data_ptr() for k,v in orig.state_dict().items()}
    assert enable_native_model_int4(model,dispatch)==1
    new=layer.self_attn.q_proj
    assert isinstance(new,NativeInt4Linear)
    assert layer.self_attn.o_proj is untouched
    assert model.lm_head.weight is model.model.embed_tokens.weight
    assert ptrs=={k:v.data_ptr() for k,v in new.state_dict().items()}
    with pytest.raises(TypeError,match="activate twice"):
        enable_native_model_int4(model,dispatch)


@CUDA
@torch.no_grad()
@pytest.mark.parametrize("k,n,m,bias",[
    (896,896,4,True),       # exact V3 split-8
    (896,896,4,False),      # bias mismatch, V3 auto
    (896,4864,32,False),     # exact GEMM
    (4864,896,1,False),      # exact GEMV
    (896,128,65,True),      # large prefill, GEMM
    (896,128,3,True),       # nonstandard row count, V3 auto
])
def test_projection_parity(dispatch,k,n,m,bias):
    torch.manual_seed(73)
    linear=nn.Linear(k,n,bias=bias,device="cuda",dtype=torch.float16)
    ref=Int4Linear.from_linear(linear,64)
    native=NativeInt4Linear(ref,dispatch)
    x=torch.randn(k,m,device="cuda",dtype=torch.float16).t()
    torch.testing.assert_close(native(x),ref(x),atol=.006,rtol=.005)
    x3=x.contiguous().view(1,m,k)
    torch.testing.assert_close(native(x3),ref(x3),atol=.006,rtol=.005)


@CUDA
@torch.no_grad()
@pytest.mark.parametrize("m",[1,3,4,65])
def test_model_projection_graph(dispatch,m):
    k,n=896,896
    ref=Int4Linear.from_linear(nn.Linear(k,n,bias=True,device="cuda",dtype=torch.float16),64)
    native=NativeInt4Linear(ref,dispatch)
    x=torch.randn(1,m,k,device="cuda",dtype=torch.float16)
    static=x.clone()
    side=torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3): native(static)
    torch.cuda.current_stream().wait_stream(side)
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        y=native(static)
        y2=native(static)
    for delta in (0.,.5,-.75):
        static.copy_(x+delta)
        graph.replay()
        expected=ref(static)
        torch.testing.assert_close(y,expected,atol=.006,rtol=.005)
        torch.testing.assert_close(y2,expected,atol=.006,rtol=.005)


@CUDA
@torch.no_grad()
def test_reject_profile_group_mismatch():
    p=DispatchProfile.load(PROFILE_PATH)
    other=32 if p.group_size!=32 else 64
    with pytest.raises(ValueError,match="group size"):
        prepare_int4_backend("cuda",torch.float16,other,backend="adaptive",profile_path=PROFILE_PATH)
