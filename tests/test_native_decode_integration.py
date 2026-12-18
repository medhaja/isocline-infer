import pytest
import torch
from types import SimpleNamespace

from isocline_infer.models import native_decode as nd
from isocline_infer.models.paged_attention import vectorized_decode_attention
from isocline_infer.models.attention import Attention
from isocline_infer.memory.paged_cache import PagedKVCache

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.fixture(scope="module")
def kernels():
    return nd.initialize_native_paged_attention()


def case(rows, width, device="cuda"):
    cfg = SimpleNamespace(num_hidden_layers=2, num_key_value_heads=2, head_dim=64)
    cache = PagedKVCache(cfg, num_blocks=128, block_size=16, device=device)
    cache.reserve_graph_scratch(32)
    cache.keys.normal_()
    cache.values.normal_()
    q = torch.randn(1, rows, 14, 64, device=device, dtype=torch.float16).transpose(1, 2)
    capacity = cache.keys.shape[1] * cache.keys.shape[2]
    slots = torch.randint(capacity, (rows, width), device=device)
    lengths = torch.randint(max(1, width // 2), width + 1, (rows,), device=device)
    lengths[0] = width
    valid = torch.arange(width, device=device)[None, :] < lengths[:, None]
    slots = torch.where(valid, slots, slots[:, :1]).flatten().contiguous()
    slots[0] = capacity - 1  # Graph scratch slot beyond allocator capacity.
    return q, cache, (slots, valid.contiguous())


def spies(monkeypatch, kernels):
    calls = []
    class Spy:
        def __init__(self, name, kernel):
            self.name, self.kernel = name, kernel
        def forward(self, *args):
            calls.append(self.name)
            return self.kernel.forward(*args)
    monkeypatch.setattr(nd, "_V1", Spy("v1", kernels[0]))
    monkeypatch.setattr(nd, "_V2", Spy("v2", kernels[1]))
    monkeypatch.setattr(nd, "NATIVE_PAGED_ATTENTION_ENABLED", True)
    return calls


@pytest.mark.parametrize("rows,width,backend", [(1,64,"v1"),(4,128,"v2"),(8,256,"v2"),(32,512,"v2")])
@torch.inference_mode()
def test_dispatch(monkeypatch, kernels, rows, width, backend):
    q, cache, metadata = case(rows, width)
    calls = spies(monkeypatch, kernels)
    expected = vectorized_decode_attention(q, cache, 1, metadata)
    actual = nd.decode_attention(q, cache, 1, metadata)
    assert calls == [backend]
    torch.testing.assert_close(actual, expected, atol=5e-3, rtol=5e-3)
    assert actual.shape == q.shape


@torch.inference_mode()
def test_disabled(monkeypatch, kernels):
    q, cache, metadata = case(4, 64)
    calls = spies(monkeypatch, kernels)
    monkeypatch.setattr(nd, "NATIVE_PAGED_ATTENTION_ENABLED", False)
    torch.testing.assert_close(nd.decode_attention(q, cache, 0, metadata),
                               vectorized_decode_attention(q, cache, 0, metadata), atol=0, rtol=0)
    assert not calls


@torch.inference_mode()
def test_unsupported_width(monkeypatch, kernels):
    q, cache, metadata = case(1, 2049)
    calls = spies(monkeypatch, kernels)
    torch.testing.assert_close(nd.decode_attention(q, cache, 0, metadata),
                               vectorized_decode_attention(q, cache, 0, metadata), atol=0, rtol=0)
    assert not calls


@torch.inference_mode()
def test_actual_attention_layer(monkeypatch, kernels):
    torch.manual_seed(42)
    _, cache, metadata = case(4, 128)
    slots, valid = metadata
    # Ensure the new write slots are disjoint, one per request, and included in metadata.
    slots2 = slots.reshape(4,128)
    write_slots = torch.arange(4, device="cuda", dtype=torch.long)
    slots2.copy_(slots2.clamp_min(4))
    positions = valid.sum(dim=1).long() - 1
    slots2.scatter_(1, positions[:,None], write_slots[:,None])
    batch = SimpleNamespace(positions=positions, write_slots=write_slots)
    layer = Attention().cuda().half().eval()
    x = torch.randn(1,4,896,device="cuda",dtype=torch.float16)
    calls = spies(monkeypatch, kernels)
    monkeypatch.setattr(nd, "NATIVE_PAGED_ATTENTION_ENABLED", False)
    expected = layer.forward_batch(x, cache, 0, batch, decode_metadata=metadata)
    monkeypatch.setattr(nd, "NATIVE_PAGED_ATTENTION_ENABLED", True)
    actual = layer.forward_batch(x, cache, 0, batch, decode_metadata=metadata)
    assert calls == ["v2"]
    torch.testing.assert_close(actual, expected, atol=5e-3, rtol=5e-3)


@torch.inference_mode()
def test_graph_dynamic_metadata(monkeypatch, kernels):
    q, cache, metadata = case(8, 256)
    slots, valid = metadata
    monkeypatch.setattr(nd, "NATIVE_PAGED_ATTENTION_ENABLED", True)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3): nd.decode_attention(q, cache, 0, metadata)
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = nd.decode_attention(q, cache, 0, metadata)
    for _ in range(5):
        q.copy_(torch.randn_like(q))
        slots.random_(0, cache.keys.shape[1]*cache.keys.shape[2])
        valid.copy_(torch.rand(valid.shape, device="cuda") > 0.5)
        valid[:,0] = True
        graph.replay()
        torch.cuda.synchronize()
        expected = vectorized_decode_attention(q, cache, 0, metadata)
        torch.testing.assert_close(output, expected, atol=5e-3, rtol=5e-3)
