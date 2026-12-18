import pytest
import torch

from isocline_infer.config import ModelConfig
from isocline_infer.memory.int8_paged_cache import create_paged_cache
from isocline_infer.memory.packed_kv_reference import (
    FORMATS, PackedKVLayout, PackedKVStorage, PackedKVReferenceCache,
    quantize, unpack, dequantize,
)
from isocline_infer.memory.int8_kv_reference import reference_gqa_decode
from isocline_infer.memory.prefix_cache import PrefixCache
from isocline_infer.models.native_decode import decode_attention

MODES = list(FORMATS)
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def layout(mode, scratch=0):
    k, v, g = FORMATS[mode]
    return PackedKVLayout(2, 64, 16, 2, 64, scratch,
                          key_bits=k, value_bits=v, group_size=g)


@pytest.mark.parametrize("mode", MODES)
def test_layout(mode):
    l = layout(mode, 17)
    assert l.physical_slots == 1056
    assert l.packed_bytes_per_token == {
        "int4_g16": 384, "int4_g8": 512,
        "k8v4_g16": 512, "k4v8_g16": 512,
    }[mode]
    assert l.packed_bytes == l.physical_slots * l.packed_bytes_per_token


@pytest.mark.parametrize("device", DEVICES)
def test_nibble_order(device):
    p = torch.tensor([0, 0x17, 0x9F, 0xF8] * 8, device=device, dtype=torch.uint8)
    q = unpack(p, 4)
    assert q.tolist() == [0, 0, 7, 1, -1, -7, -8, -1] * 8


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("group", [8, 16])
def test_quantization(device, bits, group):
    torch.manual_seed(425)
    x = torch.randn(3, 5, 64, device=device, dtype=torch.float16)
    x[0, :, :group] = 0
    p, s = quantize(x, bits, group)
    limit = 7 if bits == 4 else 127
    xf = x.float().reshape(3, 5, 64//group, group)
    peak = xf.abs().amax(-1)
    expected_s = torch.where(peak == 0, 1., peak / limit)
    expected_q = (xf / expected_s.unsqueeze(-1)).round().clamp(-limit, limit).to(torch.int8)
    torch.testing.assert_close(s, expected_s, atol=0, rtol=0)
    assert torch.equal(unpack(p, bits), expected_q.reshape_as(x))
    if bits == 4:
        # Verify packed bytes independently from the implementation.
        n = expected_q.reshape_as(x).to(torch.int16) % 16
        assert torch.equal(p, (n[..., ::2] + 16*n[..., 1::2]).to(torch.uint8))
    y = dequantize(p, s, bits, group, dtype=torch.float32)
    assert ((y-x.float()).abs() <= s.repeat_interleave(group, -1)*.5002+1e-6).all()
    assert (y[0, :, :group] == 0).all()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("n", [1, 7, 257])
def test_storage(device, mode, n):
    torch.manual_seed(426)
    l = layout(mode, 17)
    s = PackedKVStorage(l, device)
    assert s.memory_bytes == l.packed_bytes
    assert s.scratch_mapping().tolist() == list(range(1024, 1041))
    slots = torch.randperm(1024, device=device)[:n]
    x = torch.randn(1, n, 2, 64, dtype=torch.float16, device=device).transpose(1, 2)
    v = x * 2
    s.write(1, slots, x, v)
    for t, bits, result in zip((x, v), (l.key_bits, l.value_bits), s.gather(1, slots)):
        p, scales = quantize(t, bits, l.group_size)
        ref = dequantize(p, scales, bits, l.group_size)
        torch.testing.assert_close(result, ref, atol=0, rtol=0)
    # Untouched layer + scratch remain finite zero; logical reordering works.
    assert all(torch.count_nonzero(x).item() == 0 for x in s.gather(0, slots))
    for a, b in zip(s.gather(1, slots.flip(0)), s.gather(1, slots)):
        torch.testing.assert_close(a, b.flip(2), atol=0, rtol=0)


cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@cuda
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("width", [1, 33, 257])
@torch.no_grad()
def test_decode(mode, width):
    torch.manual_seed(427)
    c = PackedKVReferenceCache(ModelConfig(num_hidden_layers=1), 64, 16, mode=mode)
    n = 3*width
    slots = torch.randperm(1024, device="cuda")[:n]
    x = torch.randn(1, 2, n, 64, device="cuda", dtype=torch.float16)
    v = torch.randn_like(x)
    c.write(0, slots, x, v)
    slots = slots.reshape(3, width)
    valid = torch.arange(width, device="cuda")[None, :] < torch.tensor(
        [width, max(1,width//2), 1], device="cuda")[:,None]
    q = torch.randn(1, 14, 3, 64, device="cuda", dtype=torch.float16)
    k, v = c._storage.gather_tokens(0, slots)
    ref = reference_gqa_decode(q[0].transpose(0,1), k, v, valid).transpose(0,1).unsqueeze(0)
    out = decode_attention(q, c, 0, (slots.masked_fill(~valid, -1).flatten(), valid))
    torch.testing.assert_close(out, ref, atol=.003, rtol=.005)


@cuda
@pytest.mark.parametrize("mode", MODES)
@torch.no_grad()
def test_factory_cow(mode, monkeypatch):
    monkeypatch.setenv("ISOCLINE_INFER_KV_CACHE_DTYPE", mode)
    c = create_paged_cache(ModelConfig(num_hidden_layers=2), 8, 16)
    assert isinstance(c, PackedKVReferenceCache)
    assert c.memory_bytes == 128*c.bytes_per_token
    scratch = c.reserve_graph_scratch(17)
    assert scratch.tolist() == list(range(128,145))
    assert c._storage.memory_bytes == 160*c.bytes_per_token
    p = PrefixCache(c)
    parent = c.create_request("parent")
    c.reserve(parent, 19)
    slots = c.slot_mapping(parent, 0, 19)
    for layer in range(2):
        x = torch.randn(1,2,19,64,device="cuda",dtype=torch.float16)
        c.write(layer, slots, x, x*2)
    c.commit(parent, 19)
    child = p.fork(parent, "child")
    old = parent.block_table[-1]
    assert p.copy_on_write(child)
    new = child.block_table[-1]
    for t in c._storage.buffers():
        assert torch.equal(t[:,old,:3], t[:,new,:3])
    c.release_request(child)
    c.release_request(parent)
    assert c.allocator.num_free == 8


@cuda
@pytest.mark.parametrize("mode", MODES)
@torch.no_grad()
def test_graph(mode):
    c = PackedKVReferenceCache(ModelConfig(num_hidden_layers=1), 64, 16, mode=mode)
    torch.manual_seed(428)
    slots = torch.arange(128, device="cuda")
    x = torch.randn(1,2,128,64,device="cuda",dtype=torch.float16)
    c.write(0, slots, x, x*2)
    update = torch.tensor([4,68],device="cuda")
    valid = torch.ones(2,64,device="cuda",dtype=torch.bool)
    q = torch.randn(1,14,2,64,device="cuda",dtype=torch.float16)
    nk = torch.randn(1,2,2,64,device="cuda",dtype=torch.float16)
    nv = torch.randn_like(nk)
    def run():
        c.write(0,update,nk,nv)
        return decode_attention(q,c,0,(slots,valid))
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):run()
    torch.cuda.current_stream().wait_stream(side)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):out = run()
    for step in range(3):
        nk.normal_(); nv.normal_(); q.normal_()
        update.copy_(torch.tensor([5+step,69+step],device="cuda"))
        valid[1,40+step:] = False
        g.replay()
        expected = decode_attention(q,c,0,(slots,valid))
        torch.testing.assert_close(out,expected,atol=.001,rtol=.003)

def test_fp16_default_preserved(monkeypatch):
    from isocline_infer.memory.paged_cache import PagedKVCache
    monkeypatch.delenv("ISOCLINE_INFER_KV_CACHE_DTYPE", raising=False)
    c = create_paged_cache(ModelConfig(num_hidden_layers=1), 2, 16, "cpu")
    assert type(c) is PagedKVCache
