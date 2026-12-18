import pytest
import torch
from torch import nn
from torch.nn import functional as F

from isocline_infer.models.quantization import (
    Int8Linear, quantize_model_int8, quantize_per_channel_int8,
)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_quantization_error_bound(dtype):
    torch.manual_seed(17)
    weight = torch.randn(11, 97, dtype=dtype)
    q, scales = quantize_per_channel_int8(weight)
    restored = q.float() * scales[:, None]
    assert q.dtype == torch.int8 and q.is_contiguous()
    assert scales.dtype == torch.float32 and scales.is_contiguous()
    assert int(q.min()) >= -127 and int(q.max()) <= 127
    assert torch.all((restored - weight.float()).abs() <= scales[:, None] / 2 + 1e-6)


def test_zero_and_small_rows():
    w = torch.tensor([[0., 0., 0.], [1e-8, -2e-8, 1e-9], [127., -127., 0.]])
    q, s = quantize_per_channel_int8(w)
    assert torch.equal(q[0], torch.zeros(3, dtype=torch.int8))
    assert s[0] == 1
    assert s[1] > 0 and s[1] < 1e-8
    assert torch.equal(q[2], torch.tensor([127, -127, 0], dtype=torch.int8))
    assert torch.isfinite(s).all()


@pytest.mark.parametrize("bad", [float('nan'), float('inf'), -float('inf')])
def test_nonfinite_rejected(bad):
    with pytest.raises(ValueError, match="non-finite"):
        quantize_per_channel_int8(torch.tensor([[bad, 1.]]))


@pytest.mark.parametrize("shape", [(2, 3), (1, 2, 3), (3,)])
@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_linear_reference(shape, bias, dtype):
    torch.manual_seed(31)
    original = nn.Linear(3, 5, bias=bias, dtype=dtype).eval()
    layer = Int8Linear.from_linear(original)
    x = torch.randn(shape, dtype=dtype)
    w = layer.qweight.float() * layer.scales[:, None]
    expected = F.linear(x, w.to(dtype), original.bias)
    torch.testing.assert_close(layer(x), expected, atol=0, rtol=0)
    assert layer(x).shape == (*shape[:-1], 5)
    assert layer(x).dtype == dtype
    assert list(layer.parameters()) == []
    assert set(layer.state_dict()) == ({"qweight", "scales", "bias"} if bias else {"qweight", "scales"})


@pytest.mark.parametrize("in_features,out_features", [(896,896),(896,128),(896,4864),(4864,896)])
def test_qwen_projection_accuracy(in_features, out_features):
    torch.manual_seed(29)
    linear = nn.Linear(in_features, out_features, dtype=torch.float32)
    layer = Int8Linear.from_linear(linear)
    x = torch.randn(4, in_features)
    with torch.no_grad():
        ref, actual = linear(x), layer(x)
    relative_rmse = (actual-ref).square().mean().sqrt() / ref.square().mean().sqrt()
    assert relative_rmse < 0.02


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


def test_model_replacement_and_tied_weights():
    model = TinyQwen().half().eval()
    tied = model.lm_head.weight
    norm = model.model.layers[0].norm
    old_bias = model.model.layers[0].self_attn.q_proj.bias.detach().clone()
    weights = [m.weight for layer in model.model.layers for m in layer.modules() if isinstance(m, nn.Linear)]
    expected_before = sum(w.numel()*w.element_size() for w in weights)
    expected_elements = sum(w.numel() for w in weights)
    report = quantize_model_int8(model)
    quantized = [m for m in model.modules() if isinstance(m, Int8Linear)]
    assert report.layers == len(quantized) == 14
    assert report.weight_elements == expected_elements
    assert report.original_bytes == expected_before
    assert report.quantized_bytes == sum(m.qweight.numel() + 4*m.scales.numel() for m in quantized)
    assert model.lm_head.weight is tied is model.model.embed_tokens.weight
    assert model.model.layers[0].norm is norm
    torch.testing.assert_close(model.model.layers[0].self_attn.q_proj.bias, old_bias)
    with pytest.raises(TypeError, match="unquantized"):
        quantize_model_int8(model)


def test_state_dict_roundtrip():
    linear = nn.Linear(8, 4)
    a = Int8Linear.from_linear(linear)
    b = Int8Linear.from_linear(nn.Linear(8, 4))
    b.load_state_dict(a.state_dict(), strict=True)
    x = torch.randn(2, 8)
    torch.testing.assert_close(a(x), b(x), atol=0, rtol=0)


def test_wrong_shape_rejected():
    layer = Int8Linear.from_linear(nn.Linear(8, 4))
    with pytest.raises(ValueError, match="feature"):
        layer(torch.randn(2, 7))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("rows", [1, 8, 32])
@pytest.mark.parametrize("bias", [False, True])
def test_cuda_graph_replay(rows, bias):
    torch.manual_seed(71)
    with torch.inference_mode():
        linear = nn.Linear(896, 896, bias=bias, device="cuda", dtype=torch.float16)
        layer = Int8Linear.from_linear(linear)
        static_x = torch.randn(rows, 896, device="cuda", dtype=torch.float16)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                layer(static_x)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = layer(static_x)
        for _ in range(3):
            static_x.copy_(torch.randn_like(static_x))
            expected = layer(static_x)
            graph.replay()
            torch.cuda.synchronize()
            torch.testing.assert_close(output, expected, rtol=2e-3, atol=2e-3)
