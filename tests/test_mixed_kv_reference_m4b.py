import pytest
import torch

from isocline_infer.config import ModelConfig
from isocline_infer.memory.int8_paged_cache import create_paged_cache
from isocline_infer.memory.mixed_kv_reference import (
    FORMATS, FieldSpec, MixedKVLayout, MixedKVStorage, MixedKVReferenceCache,
    quantize_field, unpack_field, dequantize_field,
)
from isocline_infer.memory.int8_kv_reference import reference_gqa_decode
from isocline_infer.memory.prefix_cache import PrefixCache
from isocline_infer.models.native_decode import decode_attention

MODES = list(FORMATS)
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
SPECS = list(dict.fromkeys(s for fields in FORMATS.values() for s in fields))


def layout(mode, scratch=0):
    return MixedKVLayout(2, 64, 16, 2, 64, scratch, mode=mode)


@pytest.mark.parametrize("mode", MODES)
def test_layout(mode):
    l = layout(mode, 17)
    expected = {
        "k8g16_v4s8": 120, "k8g16_v4s4": 136,
        "k8g16_v4a16": 120, "k8g16_v4a8": 136,
        "k8g8_v4a16": 128, "k8g32_v4a8": 136,
    }[mode]
    assert l.physical_slots == 1056
    assert l.bytes_per_head_token == expected
    assert l.mixed_bytes_per_token == 4*expected
    assert l.mixed_bytes == l.physical_slots*l.mixed_bytes_per_token


@pytest.mark.parametrize("device", DEVICES)
def test_unsigned_and_signed_nibbles(device):
    p = torch.tensor([0, 0x17, 0x9F, 0xF8] * 8, device=device, dtype=torch.uint8)
    assert unpack_field(p, FieldSpec(4,8,affine=True)).tolist() == [0,0,7,1,15,9,8,15]*8
    assert unpack_field(p, FieldSpec(4,8)).tolist() == [0,0,7,1,-1,-7,-8,-1]*8


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("spec", SPECS)
def test_field_quantization(device, spec):
    torch.manual_seed(501)
    x = (torch.randn(3,5,64,device=device,dtype=torch.float16)*2+3)
    x[0,:,:spec.group] = 0
    x[1,:,:spec.group] = 1.5
    data, scale, offset = quantize_field(x,spec)
    a = x.float().reshape(3,5,spec.groups,spec.group)
    if spec.affine:
        lo=a.amin(-1); span=a.amax(-1)-lo
        exact_scale=torch.where(span==0,1.,span/15.)
        torch.testing.assert_close(offset,lo.to(spec.dtype),atol=0,rtol=0)
        residual=a-lo.unsqueeze(-1); qlo,qhi=0,15
    else:
        qhi=127 if spec.bits==8 else 7; qlo=-qhi
        peak=a.abs().amax(-1); exact_scale=torch.where(peak==0,1.,peak/qhi)
        residual=a
        assert offset is None
    if spec.meta_bytes==2:exact_scale=exact_scale.clamp_min(2.**-24)
    expected_scale=exact_scale.to(spec.dtype)
    torch.testing.assert_close(scale,expected_scale,atol=0,rtol=0)
    expected_q=(residual/expected_scale.float().unsqueeze(-1)).round().clamp(qlo,qhi)
    assert torch.equal(unpack_field(data,spec).reshape_as(expected_q).float(),expected_q)
    if spec.bits==4:
        n=expected_q.reshape_as(x).to(torch.int16)%16
        assert torch.equal(data,(n[...,::2]+16*n[...,1::2]).to(torch.uint8))
    y=dequantize_field(data,scale,offset,spec,dtype=torch.float32)
    ref=(expected_q*expected_scale.float().unsqueeze(-1))
    if spec.affine:ref=ref+lo.unsqueeze(-1)
    torch.testing.assert_close(y,ref.reshape_as(x),atol=0,rtol=0)
    assert (y[0,:,:spec.group]==0).all()
    # Affine constants remain exactly representable.
    if spec.affine:assert (y[1,:,:spec.group]==1.5).all()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("spec", SPECS)
def test_finite_extremes(device,spec):
    # Smallest nonzero half, maximum finite half, both signs and constants.
    x=torch.tensor([0.,2.**-24,-2.**-24,65504.,-65504.,1.,-1.,0.],
                    device=device,dtype=torch.float16).repeat(8).reshape(1,64)
    data,scale,offset=quantize_field(x,spec)
    assert torch.isfinite(scale).all() and (scale>0).all()
    assert torch.isfinite(dequantize_field(data,scale,offset,spec)).all()

@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("n", [1, 7, 257])
def test_storage(device, mode, n):
    torch.manual_seed(426)
    l = layout(mode, 17)
    s = MixedKVStorage(l, device)
    assert s.memory_bytes == l.mixed_bytes
    assert s.scratch_mapping().tolist() == list(range(1024, 1041))
    slots = torch.randperm(1024, device=device)[:n]
    x = torch.randn(1, n, 2, 64, dtype=torch.float16, device=device).transpose(1, 2)
    v = x * 2
    s.write(1, slots, x, v)
    for t, spec, result in zip((x, v), l.specs, s.gather(1, slots)):
        p, scales, offset = quantize_field(t, spec)
        ref = dequantize_field(p, scales, offset, spec)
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
    c = MixedKVReferenceCache(ModelConfig(num_hidden_layers=1), 64, 16, mode=mode)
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
    assert isinstance(c, MixedKVReferenceCache)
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
    c = MixedKVReferenceCache(ModelConfig(num_hidden_layers=1), 64, 16, mode=mode)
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
