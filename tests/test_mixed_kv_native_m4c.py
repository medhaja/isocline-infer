import pytest
import torch
from isocline_infer.config import ModelConfig
from isocline_infer.memory.int8_paged_cache import create_paged_cache
from isocline_infer.memory.mixed_kv_native_cache import NativeMixedKVCache,MODE
from isocline_infer.memory.mixed_kv_reference import MixedKVReferenceCache,FORMATS,quantize_field,unpack_field
from isocline_infer.memory.int8_kv_reference import reference_gqa_decode
from isocline_infer.memory.prefix_cache import PrefixCache
from isocline_infer.models.paged_attention import vectorized_decode_attention

pytestmark=pytest.mark.skipif(not torch.cuda.is_available(),reason="CUDA required")
def cfg(layers=1):return ModelConfig(num_hidden_layers=layers)
def cache(backend="native",blocks=64,layers=1):
    return NativeMixedKVCache(cfg(layers),blocks,16,decode_backend=backend)

@pytest.mark.parametrize("n",[1,7,32,257])
@pytest.mark.parametrize("kind",["random","constant","tiny","extreme"])
@torch.no_grad()
def test_write_gather(n,kind):
    torch.manual_seed(641)
    c=cache();slots=torch.randperm(1024,device="cuda")[:n]
    k=torch.randn(1,n,2,64,device="cuda",dtype=torch.float16).transpose(1,2)
    v=torch.randn_like(k)*2
    if kind=="constant":k.fill_(0.);v.fill_(1.5)
    if kind=="tiny":k.mul_(2.**-22);v.mul_(2.**-22)
    if kind=="extreme":
        k[:,:,0,0]=65504.;k[:,:,0,1]=-65504.
        v[:,:,0,0]=-65504.;v[:,:,0,1]=65504.
    c.write(0,slots,k,v)
    for x,(d,s,m,spec) in zip((k,v),c._storage.fields()):
        p,scale,offset=quantize_field(x[0].transpose(0,1),spec)
        got=d[0].view(-1,2,spec.width)[slots]
        actual_scale=s[0].view(-1,2,spec.groups)[slots]
        torch.testing.assert_close(actual_scale,scale,atol=2.**-24,rtol=0)
        if m is not None:assert torch.equal(m[0].view(-1,2,spec.groups)[slots],offset)
        # Float division near half-integer ties may change a payload integer
        # by one. Check each unpacked value (not the composite byte).
        assert (unpack_field(got,spec).int()-unpack_field(p,spec).int()).abs().max().item()<=1
    a=c.gather(0,slots);b=c._storage.gather(0,slots)
    for x,y in zip(a,b):
        assert torch.isfinite(x).all()
        torch.testing.assert_close(x,y,atol=0,rtol=0)
    empty=c.gather(0,torch.tensor([-1,1024],device="cuda"))
    assert all(torch.count_nonzero(x).item()==0 for x in empty)

@pytest.mark.parametrize("width",[1,32,64,65,257,512,2048])
@torch.no_grad()
def test_decode(width):
    torch.manual_seed(642)
    n=3*width;c=cache(blocks=(n+15)//16)
    slots=torch.randperm(c.num_blocks*16,device="cuda")[:n]
    k=torch.randn(1,n,2,64,device="cuda",dtype=torch.float16).transpose(1,2)
    v=torch.randn_like(k)
    c.write(0,slots,k,v)
    slots=slots.reshape(3,width)
    valid=torch.arange(width,device="cuda")[None,:]<torch.tensor([width,max(1,width//2),0],device="cuda")[:,None]
    q=torch.randn(1,3,14,64,device="cuda",dtype=torch.float16).transpose(1,2)
    kk,vv=c._storage.gather_tokens(0,slots)
    expected=reference_gqa_decode(q[0].transpose(0,1),kk,vv,valid).transpose(0,1).unsqueeze(0)
    actual=c.native_decode(q,0,(slots.masked_fill(~valid,-1).flatten(),valid))
    torch.testing.assert_close(actual,expected,atol=.001,rtol=.003)
    assert (actual[:,:,2]==0).all()
    valid[2,0]=True
    c.decode_backend="dense"
    meta=(slots.masked_fill(~valid,-1).flatten(),valid)
    actual=c.native_decode(q,0,meta)
    expected=vectorized_decode_attention(q,c,0,meta)
    torch.testing.assert_close(actual,expected,atol=0,rtol=0)

@pytest.mark.parametrize("backend",["native","dense"])
@torch.no_grad()
def test_graph(backend):
    c=cache(backend);torch.manual_seed(643)
    k=torch.randn(1,2,128,64,device="cuda",dtype=torch.float16)
    slots=torch.arange(128,device="cuda")
    c.write(0,slots,k,k*2)
    update=torch.tensor([4,68],device="cuda")
    valid=torch.ones(2,64,device="cuda",dtype=torch.bool)
    q=torch.randn(1,14,2,64,device="cuda",dtype=torch.float16)
    nk=torch.randn(1,2,2,64,device="cuda",dtype=torch.float16);nv=torch.randn_like(nk)
    def run():
        c.write(0,update,nk,nv)
        return c.native_decode(q,0,(slots,valid))
    side=torch.cuda.Stream();side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):run()
    torch.cuda.current_stream().wait_stream(side)
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):out=run()
    for step in range(3):
        nk.normal_();nv.normal_();q.normal_()
        update.copy_(torch.tensor([5+step,69+step],device="cuda"))
        valid[1,40+step:]=False
        g.replay()
        expected=c.native_decode(q,0,(slots,valid))
        torch.testing.assert_close(out,expected,atol=.001,rtol=.003)

@pytest.mark.parametrize("backend",["native","dense","reference"])
@torch.no_grad()
def test_factory_cow(backend,monkeypatch):
    monkeypatch.setenv("ISOCLINE_INFER_KV_CACHE_DTYPE",MODE)
    monkeypatch.setenv("ISOCLINE_INFER_MIXED_KV_DECODE",backend)
    c=create_paged_cache(cfg(2),8,16)
    assert type(c) is (MixedKVReferenceCache if backend=="reference" else NativeMixedKVCache)
    assert c.bytes_per_token==2*2*128
    assert c.memory_bytes==128*c.bytes_per_token
    scratch=c.reserve_graph_scratch(17)
    assert scratch.tolist()==list(range(128,145))
    assert c._storage.memory_bytes==160*c.bytes_per_token
    p=PrefixCache(c);parent=c.create_request("parent")
    c.reserve(parent,19);slots=c.slot_mapping(parent,0,19)
    for layer in range(2):
        x=torch.randn(1,2,19,64,device="cuda",dtype=torch.float16);c.write(layer,slots,x,x*2)
    c.commit(parent,19);child=p.fork(parent,"child")
    old=parent.block_table[-1]
    assert p.copy_on_write(child)
    new=child.block_table[-1]
    for t in c._storage.buffers():assert torch.equal(t[:,old,:3],t[:,new,:3])
    c.release_request(child);c.release_request(parent)
    assert c.allocator.num_free==8

def test_default_preserved(monkeypatch):
    from isocline_infer.memory.paged_cache import PagedKVCache
    monkeypatch.delenv("ISOCLINE_INFER_KV_CACHE_DTYPE",raising=False)
    c=create_paged_cache(cfg(),2,16,"cpu")
    assert type(c) is PagedKVCache
