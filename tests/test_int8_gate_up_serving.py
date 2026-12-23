from types import SimpleNamespace

import pytest
import torch

from isocline_infer.config import ModelConfig
from isocline_infer.engine.request import InferenceRequest
from isocline_infer.models import fp16_accumulation, int8_gate_up
from isocline_infer.models.mlp import SwiGLU
from isocline_infer.models.qwen import QwenForCausalLM

SM86 = torch.cuda.is_available() and torch.cuda.get_device_capability() == (8, 6)


def test_install_wires_every_layer_and_keeps_other_layers(monkeypatch):
    pytest.importorskip("triton")
    import isocline_infer.kernels.w8a8_fused_swiglu as fused
    import isocline_infer.kernels.w8a8_triton as w8a8
    import isocline_infer.models.w8a8_smoothing as smoothing
    model = QwenForCausalLM(ModelConfig(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2)).half().eval().requires_grad_(False)
    calls = []

    def kernel(x, weights, scales, *, inverse_scale, tile):
        calls.append(x.shape[1])
        assert tile == int8_gate_up.TILE and x.is_contiguous()
        gate, up = ((x.float() * inverse_scale) @ w.T for w in weights.split(64))
        return (torch.nn.functional.silu(gate) * up).half()

    monkeypatch.setattr(smoothing, "calibrate", lambda m, path, mode: (
        {f"{i}.gate_up": torch.full((32,), 2.) for i in range(2)}, {}))
    monkeypatch.setattr(w8a8, "quantize_weights", lambda w, input_scale: (w.float() * input_scale, torch.ones(len(w))))
    monkeypatch.setattr(fused, "fused_gate_up", kernel)
    ids = torch.arange(9)[None]
    with torch.inference_mode():
        before = model(ids)
        prepared = int8_gate_up.install(model, "path")
        assert len(prepared) == 2 and calls == [1]
        # Accumulation still applies to the FP16 projections around it.
        assert fp16_accumulation.install(model, "all") == 15
        after = model(ids)
    assert calls == [1, 9, 9]
    assert torch.allclose(before.float(), after.float(), atol=.02, rtol=.02)
    with pytest.raises(ValueError):
        int8_gate_up.install(model, "path")


def test_flag(monkeypatch):
    monkeypatch.delenv(int8_gate_up.FLAG, raising=False)
    assert not int8_gate_up.enabled()
    monkeypatch.setenv(int8_gate_up.FLAG, "1")
    assert int8_gate_up.enabled()
    monkeypatch.setenv(int8_gate_up.FLAG, "yes")
    with pytest.raises(ValueError):
        int8_gate_up.enabled()


def test_pending_tokens_without_joining_history():
    r = InferenceRequest("a", [1, 2, 3])
    for length, output, pending, decode in ((0, [], 3, False), (2, [], 1, False), (3, [9], 1, True), (0, [9, 8], 5, False)):
        r.state, r.output_tokens = SimpleNamespace(length=length), output
        assert r.pending_tokens == len(r.known_tokens) - length == pending
        assert r.is_decode == decode
        if decode:
            assert r.known_tokens[length:length + 1] == r.output_tokens[-1:]


@pytest.mark.skipif(not SM86, reason="SM86 required")
def test_result_does_not_depend_on_the_batch():
    from triton.runtime.jit import JITFunction
    torch.manual_seed(3)
    mlp = SwiGLU(896, 4864).cuda().half().eval().requires_grad_(False)
    scale = torch.rand(896, device="cuda") + .5
    cache = int8_gate_up.Int8GateUp(mlp, scale)
    x = torch.randn(1, 700, 896, device="cuda").half()
    # Look only at gate/up: FP16 down_proj may round differently per shape.
    cache.mlp = SimpleNamespace(down_proj=lambda y: y)
    compiled, previous = [], JITFunction.compiled_hook
    with torch.inference_mode():
        full = cache.forward(x)
        reference = torch.nn.functional.silu(mlp.gate_proj(x).float()) * mlp.up_proj(x).float()
        assert (full.float() - reference).square().mean().sqrt() < .05 * reference.square().mean().sqrt()
        try:
            JITFunction.compiled_hook = lambda *a, **k: compiled.append(1)
            for n in (1, 15, 16, 17, 64, 65, 255, 256, 511):
                assert torch.equal(cache.forward(x[:, :n]), full[:, :n]), n
        finally:
            JITFunction.compiled_hook = previous
    assert not compiled
