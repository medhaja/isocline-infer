"""Native write/decode parity and graph replay on the target GPU."""
import pytest
import torch
from isocline_infer.kernels import int8_kv_native as native
from isocline_infer.memory.int8_kv_layout import Int8KVLayout
from isocline_infer.memory.int8_kv_reference import Int8PagedKVStorage,reference_gqa_decode

pytestmark=pytest.mark.skipif(not torch.cuda.is_available(),reason="CUDA required")

@pytest.fixture(scope="module",autouse=True)
def extension():
    native.load_extension()

def write(cache,slots,k,v):
    native.write(k,v,slots,cache.keys[0],cache.values[0],cache.key_scales[0],cache.value_scales[0])

def decode(cache,q,slots,valid):
    return native.decode(q,cache.keys[0],cache.values[0],cache.key_scales[0],cache.value_scales[0],
                         slots.reshape(-1).contiguous(),valid.contiguous())

@pytest.mark.parametrize("n",[1,8,31,128,257])
@pytest.mark.parametrize("heads",[1,2,4])
@torch.no_grad()
def test_write(n,heads):
    torch.manual_seed(833)
    l=Int8KVLayout(1,64,16,heads,64)
    actual=Int8PagedKVStorage(l,"cuda");ref=Int8PagedKVStorage(l,"cuda")
    slots=torch.randperm(l.physical_slots,device="cuda")[:n]
    k=torch.randn(1,n,heads,64,device="cuda",dtype=torch.float16).transpose(1,2)
    v=torch.randn_like(k)*2
    k[:,:,0,:].zero_()
    # K has a noncontiguous token/head layout and V has distinct scales.
    ref.write(0,slots,k,v);write(actual,slots,k,v)
    for actual_scale,ref_scale in ((actual.key_scales,ref.key_scales),(actual.value_scales,ref.value_scales)):
        torch.testing.assert_close(actual_scale[0].view(-1,heads)[slots],
                                   ref_scale[0].view(-1,heads)[slots],atol=1e-7,rtol=1e-6)
    for a,b,scales in zip(actual.gather_tokens(0,slots,dtype=torch.float32),
                          ref.gather_tokens(0,slots,dtype=torch.float32),(actual.key_scales,actual.value_scales)):
        # Tie rounding may differ by one quantum; enforce that bound.
        assert ((a-b).abs()<=scales[0].view(-1,heads)[slots].unsqueeze(-1)*1.001+1e-6).all()
    for q,s,expected in ((actual.keys,actual.key_scales,k),(actual.values,actual.value_scales,v)):
        qv=q[0].view(-1,heads,64)[slots];sv=s[0].view(-1,heads)[slots]
        y=qv.float()*sv.unsqueeze(-1)
        x=expected[0].transpose(0,1).float()
        assert ((y-x).abs()<=sv.unsqueeze(-1)*.5002+1e-6).all()
        assert (qv>=-127).all() and torch.isfinite(sv).all() and (sv>0).all()
    assert (actual.key_scales[0].view(-1,heads)[slots[0]]==1).all()

@pytest.mark.parametrize("width",[1,31,63,64,65,127,257,2048])
@pytest.mark.parametrize("heads",[2,14])
@torch.no_grad()
def test_decode(width,heads):
    torch.manual_seed(834)
    l=Int8KVLayout(1,512,16,2,64)
    c=Int8PagedKVStorage(l,"cuda")
    b=3
    allslots=torch.randperm(l.physical_slots,device="cuda")[:b*width]
    k=torch.randn(1,b*width,2,64,device="cuda",dtype=torch.float16).transpose(1,2)
    v=torch.randn_like(k)
    write(c,allslots,k,v)
    valid=torch.arange(width,device="cuda")[None,:]<torch.tensor([width,max(1,width//2),0],device="cuda")[:,None]
    slots=allslots.reshape(b,width).clone()
    slots[~valid]=-1
    q=torch.randn(1,b,heads,64,device="cuda",dtype=torch.float16).transpose(1,2)
    kk,vv=c.gather_tokens(0,slots.clamp_min(0),dtype=torch.float32)
    expected=reference_gqa_decode(q[0].transpose(0,1),kk,vv,valid).transpose(0,1).unsqueeze(0)
    actual=decode(c,q,slots,valid)
    torch.testing.assert_close(actual,expected,atol=.001,rtol=.003)
    assert torch.isfinite(actual).all() and (actual[:,:,2]==0).all()

@torch.no_grad()
def test_graph_updates():
    torch.manual_seed(835)
    l=Int8KVLayout(1,32,16,2,64)
    c=Int8PagedKVStorage(l,"cuda")
    ix=torch.arange(l.physical_slots,device="cuda")
    k=torch.randn(1,2,len(ix),64,device="cuda",dtype=torch.float16)
    v=torch.randn_like(k);write(c,ix,k,v)
    write_slots=torch.tensor([12,15],device="cuda")
    newk=torch.randn(1,2,2,64,device="cuda",dtype=torch.float16);newv=torch.randn_like(newk)
    q=torch.randn(1,14,2,64,device="cuda",dtype=torch.float16)
    slots=torch.arange(2*65,device="cuda").reshape(2,65)
    valid=torch.ones(2,65,device="cuda",dtype=torch.bool)
    def run():
        write(c,write_slots,newk,newv)
        return decode(c,q,slots,valid)
    side=torch.cuda.Stream();side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):run()
    torch.cuda.current_stream().wait_stream(side)
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):out=run()
    for step in range(3):
        q.normal_();newk.normal_();newv.normal_()
        write_slots.copy_(torch.tensor([16+step,80+step],device="cuda"))
        valid[1,53:]=False
        slots[1,53:]=-1
        graph.replay()
        yk,yv=c.gather_tokens(0,write_slots)
        torch.testing.assert_close(yk,newk[0].transpose(0,1),atol=.025,rtol=.01)
        torch.testing.assert_close(yv,newv[0].transpose(0,1),atol=.025,rtol=.01)
        kk,vv=c.gather_tokens(0,slots.clamp_min(0),dtype=torch.float32)
        expected=reference_gqa_decode(q[0].transpose(0,1),kk,vv,valid).transpose(0,1).unsqueeze(0)
        torch.testing.assert_close(out,expected,atol=.001,rtol=.003)

@torch.no_grad()
def test_invalid_input():
    c=Int8PagedKVStorage(Int8KVLayout(1,2,16,2,64),"cuda")
    q=torch.zeros(1,14,1,64,device="cuda",dtype=torch.float16)
    slot=torch.zeros(1,1,device="cuda",dtype=torch.long)
    mask=torch.ones_like(slot,dtype=torch.bool)
    with pytest.raises(RuntimeError):decode(c,q.float(),slot,mask)
    with pytest.raises(RuntimeError):decode(c,q,slot.int(),mask)
    with pytest.raises(RuntimeError):decode(c,q,slot,mask.float())
