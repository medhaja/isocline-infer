import os
import pytest
import torch
from torch import nn
from isocline_infer.models import weight_loader
from isocline_infer.models.int4_quantization import Int4Linear
from isocline_infer.models.quantization import Int8Linear
from isocline_infer.models.int4_native_model import NativeInt4Linear
from isocline_infer.models.native_mixed_policy import PRESETS,projection_counts,policy_for
from isocline_infer.models.native_mixed_quantization import prepare_native_mixed,activate_native_mixed
from test_int4_native_model import checkpoint

CUDA=pytest.mark.skipif(not torch.cuda.is_available(),reason="CUDA required")


def verify(model,name,native):
    counts=projection_counts(policy_for(name),len(model.model.layers))
    for layer in model.model.layers:
        for path,mode in policy_for(name).items():
            m=layer.get_submodule(path)
            if mode=="fp16":assert isinstance(m,nn.Linear) and m.weight.dtype==torch.float16
            elif mode=="int4":
                assert isinstance(m,Int4Linear)
                assert isinstance(m,NativeInt4Linear)==native
            elif mode=="int8":
                assert isinstance(m,Int8Linear) and m.int8_backend==("adaptive" if native else "reference")
    assert model.lm_head.weight is model.model.embed_tokens.weight
    assert sum(isinstance(m,Int4Linear) for m in model.modules())==counts["int4"]
    assert sum(isinstance(m,Int8Linear) for m in model.modules())==counts["int8"]


@pytest.mark.parametrize("name",PRESETS)
def test_cpu_reference_loader(checkpoint,monkeypatch,name):
    monkeypatch.setenv("ISOCLINE_INFER_MIXED_POLICY",name)
    monkeypatch.setenv("ISOCLINE_INFER_INT4_BACKEND","reference")
    monkeypatch.setenv("ISOCLINE_INFER_INT8_BACKEND","reference")
    model=weight_loader.load_model(checkpoint,device="cpu",dtype=torch.float16,weight_quantization="mixed")
    verify(model,name,False)


def test_invalid_policy(checkpoint,monkeypatch):
    monkeypatch.setenv("ISOCLINE_INFER_MIXED_POLICY","unknown")
    with pytest.raises(ValueError,match="Unknown mixed"):
        weight_loader.load_model(checkpoint,device="cpu",weight_quantization="mixed")


@CUDA
@torch.no_grad()
@pytest.mark.parametrize("name",PRESETS)
def test_native_upgrade_same_storage(checkpoint,monkeypatch,name):
    monkeypatch.setenv("ISOCLINE_INFER_MIXED_POLICY",name)
    monkeypatch.setenv("ISOCLINE_INFER_INT4_BACKEND","reference")
    monkeypatch.setenv("ISOCLINE_INFER_INT8_BACKEND","reference")
    m=weight_loader.load_model(checkpoint,device="cuda",weight_quantization="mixed")
    verify(m,name,False)
    before={k:v.data_ptr() for k,v in m.state_dict().items()}
    layer=m.model.layers[0]
    data={}
    for path in policy_for(name):
        module=layer.get_submodule(path)
        x=torch.randn(3,module.in_features,device="cuda",dtype=torch.float16)
        data[path]=(x,module(x))
    plan=prepare_native_mixed("cuda",torch.float16,name=name,int4_backend="adaptive",int8_backend="adaptive")
    activate_native_mixed(m,plan)
    verify(m,name,True)
    assert before=={k:v.data_ptr() for k,v in m.state_dict().items()}
    for path,(x,y) in data.items():
        torch.testing.assert_close(layer.get_submodule(path)(x),y,atol=.006,rtol=.005)


@CUDA
@torch.no_grad()
def test_mixed_native_loader_and_graph(checkpoint,monkeypatch):
    monkeypatch.setenv("ISOCLINE_INFER_MIXED_POLICY","quality550")
    monkeypatch.setenv("ISOCLINE_INFER_INT4_BACKEND","adaptive")
    monkeypatch.setenv("ISOCLINE_INFER_INT8_BACKEND","adaptive")
    model=weight_loader.load_model(checkpoint,device="cuda",weight_quantization="mixed")
    verify(model,"quality550",True)
    layer=model.model.layers[0]
    # Compose two different precision kernels in one graph.
    # Tiny shapes make the INT8 path use its previously validated reference fallback.
    def forward(x):
        return layer.self_attn.o_proj(layer.self_attn.q_proj(x))
    static=torch.randn(4,8,device="cuda",dtype=torch.float16)
    side=torch.cuda.Stream();side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):forward(static)
    torch.cuda.current_stream().wait_stream(side)
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): y=forward(static)
    for _ in range(3):
        static.normal_()
        g.replay()
        torch.testing.assert_close(y,forward(static),atol=.006,rtol=.005)
