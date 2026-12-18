import pytest
import torch
from isocline_infer.config import ModelConfig
from isocline_infer.memory.int8_paged_cache import create_paged_cache
from isocline_infer.memory.int8_group_paged_cache import GroupInt8PagedKVCache
from isocline_infer.memory.prefix_cache import PrefixCache
from isocline_infer.memory.int8_kv_reference import reference_gqa_decode
from isocline_infer.models.paged_attention import vectorized_decode_attention

pytestmark=pytest.mark.skipif(not torch.cuda.is_available(),reason="CUDA required")
def cfg(layers=1):return ModelConfig(num_hidden_layers=layers)

def cache(group,backend="native",blocks=64,layers=1):
    return GroupInt8PagedKVCache(cfg(layers),blocks,16,"cuda",group_size=group,decode_backend=backend)

def ref_quant(x,group):
    a=x.float().reshape(*x.shape[:-1],64//group,group)
    m=a.abs().amax(-1);s=torch.where(m==0,1.,m/127.)
    q=(a/s.unsqueeze(-1)).round().clamp(-127,127).to(torch.int8)
    return q.reshape_as(x),s

def decoded(c,slots,layer=0):
    h=c.config.num_key_value_heads
    def get(q,s):
        x=q[layer].view(-1,h,64)[slots].reshape(*slots.shape,h,64//c.group_size,c.group_size)
        scale=s[layer].view(-1,h,64//c.group_size)[slots]
        return (x.float()*scale.unsqueeze(-1)).reshape(*slots.shape,h,64)
    return get(c.keys,c.key_scales),get(c.values,c.value_scales)

@pytest.mark.parametrize("group",[32,16])
@pytest.mark.parametrize("n",[1,7,32,257])
@torch.no_grad()
def test_write_gather(group,n):
    torch.manual_seed(913)
    c=cache(group);slots=torch.randperm(1024,device="cuda")[:n]
    k=torch.randn(1,n,2,64,device="cuda",dtype=torch.float16).transpose(1,2)
    v=torch.randn_like(k)*2
    k[:,:,0,:group].zero_()
    c.write(0,slots,k,v)
    got=c.gather(0,slots)
    for inp,data,scales,out in ((k,c.keys,c.key_scales,got[0]),(v,c.values,c.value_scales,got[1])):
        x=inp[0].transpose(0,1)
        refq,refs=ref_quant(x,group)
        q=data[0].view(-1,2,64)[slots];s=scales[0].view(-1,2,64//group)[slots]
        torch.testing.assert_close(s,refs,rtol=1e-6,atol=1e-7)
        assert (q.int()-refq.int()).abs().max().item()<=1
        actual=(q.reshape(n,2,64//group,group).float()*s.unsqueeze(-1)).reshape_as(x)
        assert ((actual-x.float()).abs()<=s.repeat_interleave(group,-1)*.5002+1e-6).all()
        torch.testing.assert_close(out,actual.half().transpose(0,1).unsqueeze(0),atol=0,rtol=0)

@pytest.mark.parametrize("group",[32,16])
@pytest.mark.parametrize("width",[1,64,65,257])
@torch.no_grad()
def test_decode(group,width):
    torch.manual_seed(914)
    c=cache(group)
    n=3*width;slot=torch.randperm(1024,device="cuda")[:n]
    k=torch.randn(1,n,2,64,device="cuda",dtype=torch.float16).transpose(1,2);v=torch.randn_like(k)
    c.write(0,slot,k,v)
    slots=slot.reshape(3,width)
    valid=torch.arange(width,device="cuda")[None,:]<torch.tensor([width,max(1,width//2),0],device="cuda")[:,None]
    q=torch.randn(1,3,14,64,device="cuda",dtype=torch.float16).transpose(1,2)
    kk,vv=decoded(c,slots)
    expected=reference_gqa_decode(q[0].transpose(0,1),kk,vv,valid).transpose(0,1).unsqueeze(0)
    masked=slots.masked_fill(~valid,-1)
    actual=c.native_decode(q,0,(masked.reshape(-1),valid))
    torch.testing.assert_close(actual,expected,atol=.001,rtol=.003)
    assert (actual[:,:,2]==0).all()
    # Dense route uses existing engine semantics: all rows must have >=1 valid.
    valid[2,0]=True
    c.decode_backend="dense"
    actual=c.native_decode(q,0,(slots.reshape(-1),valid))
    expected=vectorized_decode_attention(q,c,0,(slots.reshape(-1),valid))
    torch.testing.assert_close(actual,expected,atol=0,rtol=0)

@pytest.mark.parametrize("group",[32,16])
@pytest.mark.parametrize("backend",["native","dense"])
@torch.no_grad()
def test_graph(group,backend):
    c=cache(group,backend)
    torch.manual_seed(915)
    n=128;k=torch.randn(1,2,n,64,device="cuda",dtype=torch.float16);v=torch.randn_like(k)
    c.write(0,torch.arange(n,device="cuda"),k,v)
    slots=torch.arange(128,device="cuda")
    write_slots=torch.tensor([4,68],device="cuda")
    valid=torch.ones(2,64,device="cuda",dtype=torch.bool)
    q=torch.randn(1,14,2,64,device="cuda",dtype=torch.float16)
    nk=torch.randn(1,2,2,64,device="cuda",dtype=torch.float16);nv=torch.randn_like(nk)
    def run():
        c.write(0,write_slots,nk,nv)
        return c.native_decode(q,0,(slots,valid))
    side=torch.cuda.Stream();side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):run()
    torch.cuda.current_stream().wait_stream(side)
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):out=run()
    for step in range(3):
        nk.normal_();nv.normal_();q.normal_()
        write_slots.copy_(torch.tensor([5+step,69+step],device="cuda"))
        valid[1,40+step:]=False
        g.replay()
        expected=c.native_decode(q,0,(slots,valid))
        torch.testing.assert_close(out,expected,atol=.001,rtol=.003)

@pytest.mark.parametrize("group",[32,16])
@torch.no_grad()
def test_factory_memory_and_cow(group,monkeypatch):
    monkeypatch.setenv("ISOCLINE_INFER_KV_CACHE_DTYPE",f"int8_g{group}")
    monkeypatch.setenv("ISOCLINE_INFER_INT8_KV_DECODE","native")
    c=create_paged_cache(cfg(2),8,16,"cuda")
    assert isinstance(c,GroupInt8PagedKVCache)
    assert c.memory_bytes==c._storage.memory_bytes
    assert c.bytes_per_token==2*2*2*(64+4*(64//group))
    scratch=c.reserve_graph_scratch(17)
    assert scratch.tolist()==list(range(128,145))
    assert c._storage.memory_bytes==160*c.bytes_per_token
    p=PrefixCache(c);parent=c.create_request("parent")
    c.reserve(parent,19);slots=c.slot_mapping(parent,0,19)
    for layer in range(2):
        k=torch.randn(1,2,19,64,device="cuda",dtype=torch.float16);c.write(layer,slots,k,k*2)
    c.commit(parent,19);child=p.fork(parent,"child")
    old=parent.block_table[-1]
    assert p.copy_on_write(child)
    new=child.block_table[-1]
    for t in c._storage.buffers():assert torch.equal(t[:,old,:3],t[:,new,:3])
    c.release_request(child);c.release_request(parent)
    assert c.allocator.num_free==8
