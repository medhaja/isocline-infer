"""Exercise the real loader with a tiny synthetic tied-weight checkpoint."""
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from isocline_infer.models.quantization import Int8Linear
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


@pytest.mark.parametrize("env_mode,explicit,expected", [
    (None, None, 0), ("fp16", None, 0), ("int8", None, 14),
    ("int8", "fp16", 0), ("fp16", "int8", 14),
])
def test_loader_modes(checkpoint, monkeypatch, env_mode, explicit, expected):
    if env_mode is None:
        monkeypatch.delenv("ISOCLINE_INFER_WEIGHT_QUANTIZATION", raising=False)
    else:
        monkeypatch.setenv("ISOCLINE_INFER_WEIGHT_QUANTIZATION", env_mode)
    model = weight_loader.load_model(checkpoint, device="cpu", dtype=torch.float16,
                                     weight_quantization=explicit)
    assert sum(isinstance(m, Int8Linear) for m in model.modules()) == expected
    assert model.lm_head.weight is model.model.embed_tokens.weight
    assert model.lm_head.weight.dtype == torch.float16
    assert not model.training
    assert all(not p.requires_grad for p in model.parameters())
    assert all(not p.is_meta for p in model.parameters())
    x = torch.randn(1, 8, dtype=torch.float16)
    assert model.model.layers[0].self_attn.q_proj(x).dtype == torch.float16


def test_invalid_mode_rejected(checkpoint, monkeypatch):
    monkeypatch.setenv("ISOCLINE_INFER_WEIGHT_QUANTIZATION", "int3")
    with pytest.raises(ValueError, match="Unsupported weight quantization"):
        weight_loader.load_model(checkpoint, device="cpu")
