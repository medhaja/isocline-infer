
import pytest
import torch
from torch import nn

from isocline_infer.models.int4_quantization import Int4Linear
from isocline_infer.models.quantization import Int8Linear
from isocline_infer.models.mixed_quantization import PROJECTIONS, quantize_mixed_model


def tiny():
    model = nn.Module()
    model.model = nn.Module()
    model.model.embed_tokens = nn.Embedding(32, 33)
    model.model.layers = nn.ModuleList()
    for _ in range(2):
        layer = nn.Module()
        layer.self_attn = nn.Module()
        layer.mlp = nn.Module()
        for path in PROJECTIONS:
            parent, leaf = path.split(".")
            setattr(getattr(layer, parent), leaf, nn.Linear(33, 17))
        model.model.layers.append(layer)
    model.lm_head = nn.Linear(33, 32, bias=False)
    model.lm_head.weight = model.model.embed_tokens.weight
    return model.half().eval()


@pytest.mark.parametrize("group", [32, 64, 128])
@pytest.mark.parametrize("modes", [("int4",), ("int8",), ("fp16",), ("int4", "int8", "fp16")])
def test_mixed_policy(group, modes):
    m = tiny()
    tied = m.lm_head.weight
    policy = {p: modes[i % len(modes)] for i, p in enumerate(PROJECTIONS)}
    refs = {}
    for j, layer in enumerate(m.model.layers):
        for path in PROJECTIONS:
            old = layer.get_submodule(path)
            refs[j, path] = {"int4": lambda: Int4Linear.from_linear(old, group),
                             "int8": lambda: Int8Linear.from_linear(old),
                             "fp16": lambda: old}[policy[path]]()
    report = quantize_mixed_model(m, policy, group)
    types = {"int4": Int4Linear, "int8": Int8Linear, "fp16": nn.Linear}
    assert m.lm_head.weight is tied and m.model.embed_tokens.weight is tied
    assert report.counts == {mode: 2 * sum(v == mode for v in policy.values()) for mode in types}
    assert report.original_bytes == 2 * 7 * 33 * 17 * 2
    stored = 0
    x = torch.randn(2, 33, dtype=torch.float32)
    for j, layer in enumerate(m.model.layers):
        for path in PROJECTIONS:
            actual = layer.get_submodule(path)
            assert isinstance(actual, types[policy[path]])
            expected = refs[j, path]
            if isinstance(actual, nn.Linear):
                assert actual is expected
                stored += actual.weight.numel() * actual.weight.element_size()
            else:
                torch.testing.assert_close(actual(x), expected(x), rtol=0, atol=0)
                q = actual.packed_weight if isinstance(actual, Int4Linear) else actual.qweight
                stored += q.numel() * q.element_size() + actual.scales.numel() * 4
    assert report.stored_bytes == stored


@pytest.mark.parametrize("invalid", [{}, {"bogus": "int4"}, dict.fromkeys(PROJECTIONS, "int3")])
def test_invalid_policy(invalid):
    m = tiny()
    with pytest.raises(ValueError, match="Policy"):
        quantize_mixed_model(m, invalid)
    assert all(isinstance(l.get_submodule(p), nn.Linear) for l in m.model.layers for p in PROJECTIONS)


def test_repeated_conversion_rejected():
    m = tiny()
    policy = dict.fromkeys(PROJECTIONS, "int4")
    quantize_mixed_model(m, policy)
    with pytest.raises(TypeError, match="FP16 nn.Linear"):
        quantize_mixed_model(m, policy)
