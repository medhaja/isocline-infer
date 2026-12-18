"""Reference cache validation on CPU and CUDA; no changes to serving."""
import pytest
import torch
from isocline_infer.memory.int8_kv_layout import Int8KVLayout
from isocline_infer.memory.int8_kv_reference import (
    Int8PagedKVStorage,quantize_vectors,dequantize_vectors,paged_slots,reference_gqa_decode)

DEVICES=["cpu",pytest.param("cuda",marks=pytest.mark.skipif(not torch.cuda.is_available(),reason="CUDA required"))]

@pytest.mark.parametrize("device",DEVICES)
@pytest.mark.parametrize("d",[32,64,128])
def test_roundtrip(device,d):
    torch.manual_seed(741)
    x=torch.randn(19,2,d,device=device,dtype=torch.float16)
    x[0].zero_();x[1]*=100;x[2]*=.001
    q,s=quantize_vectors(x)
    y=dequantize_vectors(q,s,dtype=torch.float32)
    assert q.dtype==torch.int8 and s.dtype==torch.float32
    assert q.min().item()>=-127 and q.max().item()<=127
    assert (q[0]==0).all() and (s[0]==1).all()
    assert ((y-x.float()).abs()<=s.unsqueeze(-1)*.5001+1e-6).all()

@pytest.mark.parametrize("device",DEVICES)
def test_extremes(device):
    x=torch.tensor([[65504.,-65504.,0.,1.],[2**-24,0.,-2**-24,0.],[0.,0.,0.,0.]],device=device,dtype=torch.float16)
    q,s=quantize_vectors(x)
    y=dequantize_vectors(q,s,dtype=torch.float32)
    assert torch.isfinite(s).all() and (s>0).all()
    assert torch.isfinite(y).all()
    torch.testing.assert_close(y[1:],x[1:].float(),atol=1e-10,rtol=1e-5)
    assert y[0,0].item()==pytest.approx(65504,rel=1e-6)

@pytest.mark.parametrize("device",DEVICES)
def test_storage_and_copy_on_write(device):
    torch.manual_seed(742)
    layout=Int8KVLayout(3,5,4,2,64,5)
    cache=Int8PagedKVStorage(layout,device)
    assert cache.memory_bytes==layout.int8_bytes
    assert cache.scratch_mapping().tolist()==[20,21,22,23,24]
    slots=torch.tensor([7,4,6,5],device=device)
    snapshots=[]
    for layer in range(layout.layers):
        k=torch.randn(4,2,64,device=device,dtype=torch.float16)
        v=torch.randn_like(k)*2
        cache.write_tokens(layer,slots,k,v)
        got=cache.gather_tokens(layer,slots,dtype=torch.float32)
        for g,x in zip(got,(k,v)):
            _,s=quantize_vectors(x)
            assert ((g-x.float()).abs()<=s.unsqueeze(-1)*.5001+1e-6).all()
        snapshots.append(got)
    # Duplicate a complete physical block; scales and quantized bits must copy.
    cache.copy_block(1,3)
    for buf in cache.buffers():
        assert torch.equal(buf[:,1],buf[:,3])
    reordered=slots+8
    for layer,expected in enumerate(snapshots):
        for got,want in zip(cache.gather_tokens(layer,reordered,dtype=torch.float32),expected):
            torch.testing.assert_close(got,want,atol=0,rtol=0)
    k=torch.zeros(1,2,64,device=device,dtype=torch.float16)
    cache.write_tokens(0,reordered[:1],k,k)
    for got,want in zip(cache.gather_tokens(0,slots,dtype=torch.float32),snapshots[0]):
        torch.testing.assert_close(got,want,atol=0,rtol=0)

@pytest.mark.parametrize("device",DEVICES)
def test_single_request_and_scratch(device):
    l=Int8KVLayout(1,4,4,2,64,2);c=Int8PagedKVStorage(l,device)
    slots=torch.tensor([9,0,6],device=device)
    k=torch.randn(1,2,3,64,device=device,dtype=torch.float16);v=torch.randn_like(k)
    c.write(0,slots,k,v)
    a,b=c.gather(0,slots)
    for got,want in ((a,k),(b,v)):
        torch.testing.assert_close(got,want,atol=.025,rtol=.01)
    before=[x.clone() for x in c.gather(0,slots)]
    scratch=c.scratch_mapping();z=torch.randn(2,2,64,device=device,dtype=torch.float16)
    c.write_tokens(0,scratch,z,z)
    for got,want in zip(c.gather(0,slots),before):
        torch.testing.assert_close(got,want,atol=0,rtol=0)

def naive(query,k,v,valid):
    b,hq,d=query.shape;g=hq//k.shape[2]
    ret=[]
    for i in range(b):
        mask=valid[i]
        if not bool(mask.any()):
            ret.append(torch.zeros_like(query[i]));continue
        ki=k[i,mask].float().repeat_interleave(g,dim=1).transpose(0,1)
        vi=v[i,mask].float().repeat_interleave(g,dim=1).transpose(0,1)
        logits=(query[i].float().unsqueeze(1)*ki).sum(-1)*(d**-.5)
        ret.append((torch.softmax(logits,-1).unsqueeze(-1)*vi).sum(1).half())
    return torch.stack(ret)

@pytest.mark.parametrize("device",DEVICES)
@pytest.mark.parametrize("groups",[1,4,7])
def test_decode_fragmented_shared_and_padded(device,groups):
    torch.manual_seed(743)
    l=Int8KVLayout(2,12,4,2,64);c=Int8PagedKVStorage(l,device)
    # Fragmented, shared prefix; partially filled last block, one padded row.
    table=torch.tensor([[9,2,5],[9,7,-1],[-1,-1,-1]],device=device,dtype=torch.int32)
    lens=torch.tensor([10,7,0],device=device,dtype=torch.int32)
    slots,mask=paged_slots(table,lens,l.block_size,l.physical_blocks)
    assert slots[0,:4].tolist()==[36,37,38,39]
    assert mask.sum(1).tolist()==[10,7,0]
    k=torch.randn(l.physical_slots,2,64,device=device,dtype=torch.float16)
    v=torch.randn_like(k);c.write_tokens(1,torch.arange(l.physical_slots,device=device),k,v)
    q=torch.randn(3,2*groups,64,device=device,dtype=torch.float16)
    expected=naive(q,k[slots],v[slots],mask)
    fp=reference_gqa_decode(q,k[slots],v[slots],mask)
    torch.testing.assert_close(fp,expected,atol=.001,rtol=.001)
    y=c.decode(1,q,table,lens)
    assert torch.isfinite(y).all() and (y[-1]==0).all()
    torch.testing.assert_close(y,expected,atol=.025,rtol=.03)

@pytest.mark.parametrize("device",DEVICES)
def test_validation(device):
    c=Int8PagedKVStorage(Int8KVLayout(1,2,4,2,64),device)
    slots=torch.zeros(1,dtype=torch.long,device=device)
    z=torch.zeros(1,2,64,device=device,dtype=torch.float16)
    for layer,s,k,v in ((1,slots,z,z),(0,slots.int(),z,z),(0,slots,z.float(),z),(0,slots,z[:,:,:32],z)):
        with pytest.raises(ValueError):c.write_tokens(layer,s,k,v)
    with pytest.raises(ValueError):c.copy_block(0,2)

@pytest.mark.skipif(not torch.cuda.is_available(),reason="CUDA required")
def test_cuda_graph_updates():
    torch.manual_seed(744)
    l=Int8KVLayout(1,8,4,2,64,4)
    c=Int8PagedKVStorage(l,"cuda")
    allslots=torch.arange(l.physical_slots,device="cuda")
    k=torch.randn(l.physical_slots,2,64,device="cuda",dtype=torch.float16)
    v=torch.randn_like(k)
    c.write_tokens(0,allslots,k,v)
    write_slots=torch.tensor([4,5],device="cuda")
    newk=torch.randn(2,2,64,device="cuda",dtype=torch.float16);newv=torch.randn_like(newk)
    table=torch.tensor([[1,3],[-1,-1]],device="cuda",dtype=torch.int32)
    lens=torch.tensor([6,0],device="cuda",dtype=torch.int32)
    q=torch.randn(2,14,64,device="cuda",dtype=torch.float16)
    def run():
        c.write_tokens(0,write_slots,newk,newv)
        return c.decode(0,q,table,lens)
    side=torch.cuda.Stream();side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):run()
    torch.cuda.current_stream().wait_stream(side)
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):out=run()
    for i in range(3):
        newk.normal_();newv.normal_();q.normal_()
        write_slots.copy_(torch.tensor([8,9] if i%2 else [4,5],device="cuda"))
        table[0,0]=2 if i%2 else 1
        lens[0]=5+i
        k.index_copy_(0,write_slots,newk);v.index_copy_(0,write_slots,newv)
        graph.replay()
        slots,valid=paged_slots(table,lens,l.block_size,l.physical_blocks)
        expected=reference_gqa_decode(q,k[slots],v[slots],valid)
        torch.testing.assert_close(out,expected,atol=.025,rtol=.03)
        assert (out[1]==0).all()
