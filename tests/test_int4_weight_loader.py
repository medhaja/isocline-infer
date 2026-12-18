"""Exercise the real loader with a tiny synthetic tied-weight checkpoint."""
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from isocline_infer.models.quantization import Int8Linear
from isocline_infer.models.int4_quantization import Int4Linear, quantize_model_int4
from isocline_infer.models import weight_loader
from torch import nn

class TinyQwen(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(32, 8)
        self.model.layers = nn.ModuleList()
        for _ in range(2):
            layer = nn.Module()
            layer.self_attn = nn.Module()
            for name, out, bias in [("q_proj",8,True),("k_proj",4,True),("v_proj",4,True),("o_proj",8,False)]:
                setattr(layer.self_attn, name, nn.Linear(8, out, bias=bias))
            layer.mlp = nn.Module()
            layer.mlp.gate_proj = nn.Linear(8, 16, bias=False)
            layer.mlp.up_proj = nn.Linear(8, 16, bias=False)
            layer.mlp.down_proj = nn.Linear(16, 8, bias=False)
            layer.norm = nn.LayerNorm(8)
            self.model.layers.append(layer)
        self.lm_head = nn.Linear(8, 32, bias=False)
        self.lm_head.weight = self.model.embed_tokens.weight



class LoaderTinyQwen(TinyQwen):
    def __init__(self, config):
        super().__init__()
        self.config = config

    def tie_weights(self):
        self.lm_head.weight = self.model.embed_tokens.weight


@pytest.fixture
def checkpoint(tmp_path, monkeypatch):
    config = SimpleNamespace(tie_word_embeddings=True)
    model = LoaderTinyQwen(config)
    state = {name: t.detach().clone() for name, t in model.state_dict().items()
             if name != "lm_head.weight"}
    save_file(state, str(tmp_path / "model.safetensors"))
    monkeypatch.setattr(weight_loader, "ModelConfig", SimpleNamespace(from_pretrained=lambda _: config))
    monkeypatch.setattr(weight_loader, "QwenForCausalLM", LoaderTinyQwen)
    return tmp_path



@pytest.mark.parametrize("env_mode,explicit,expected4,expected8", [
    (None,None,0,0), ("fp16",None,0,0), ("int8",None,0,14),
    ("int4",None,14,0), ("int4","fp16",0,0),
    ("fp16","int4",14,0), ("int8","int4",14,0), ("int4","int8",0,14),
])
def test_loader_modes(checkpoint,monkeypatch,env_mode,explicit,expected4,expected8):
    if env_mode is None:
        monkeypatch.delenv("ISOCLINE_INFER_WEIGHT_QUANTIZATION",raising=False)
    else:
        monkeypatch.setenv("ISOCLINE_INFER_WEIGHT_QUANTIZATION",env_mode)
    monkeypatch.setenv("ISOCLINE_INFER_INT4_GROUP_SIZE","32")
    monkeypatch.setenv("ISOCLINE_INFER_INT8_BACKEND","reference")
    model=weight_loader.load_model(checkpoint,device="cpu",dtype=torch.float16,weight_quantization=explicit)
    assert sum(isinstance(m,Int4Linear) for m in model.modules())==expected4
    assert sum(isinstance(m,Int8Linear) for m in model.modules())==expected8
    assert model.lm_head.weight is model.model.embed_tokens.weight
    assert not model.training
    assert all(not p.requires_grad and not p.is_meta for p in model.parameters())
    assert model.model.layers[0].self_attn.q_proj(torch.randn(1,8,dtype=torch.float16)).dtype==torch.float16


@pytest.mark.parametrize("group_size",[32,64,128])
def test_conversion_report(group_size):
    model=TinyQwen().half().eval()
    tied=model.lm_head.weight
    norm=model.model.layers[0].norm
    before=sum(m.weight.numel()*m.weight.element_size() for l in model.model.layers
               for m in l.modules() if isinstance(m,nn.Linear))
    report=quantize_model_int4(model,group_size)
    modules=[m for m in model.modules() if isinstance(m,Int4Linear)]
    assert len(modules)==report.layers==14
    assert report.original_bytes==before
    assert report.quantized_bytes==sum(m.packed_weight.numel()+4*m.scales.numel() for m in modules)
    assert model.lm_head.weight is tied and model.model.layers[0].norm is norm
    with pytest.raises(TypeError,match="unquantized"):
        quantize_model_int4(model,group_size)


def test_invalid_group_flag(checkpoint,monkeypatch):
    monkeypatch.setenv("ISOCLINE_INFER_INT4_GROUP_SIZE","96")
    with pytest.raises(ValueError,match="group_size"):
        weight_loader.load_model(checkpoint,device="cpu",weight_quantization="int4")
