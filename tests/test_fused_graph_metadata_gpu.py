from types import SimpleNamespace
import pytest
import torch

from isocline_infer.engine.batch import BatchItem
from isocline_infer.engine.packed_metadata import build_packed_batch
from isocline_infer.engine.batched_graph import (
    BatchedDecodeGraphs,prepare_padded_batch,update_static_metadata)
from isocline_infer.memory.sequence import SequenceState
from isocline_infer.kernels.fused_graph_metadata import load_extension

pytestmark=pytest.mark.skipif(not torch.cuda.is_available(),reason="CUDA required")


def batch(lengths,offset):
    cache=SimpleNamespace(block_size=16,validate_state=lambda s:None)
    items=[]
    for i,length in enumerate(lengths):
        blocks=list(range(offset+i*256,offset+i*256+(length+15)//16))
        # Deliberately reverse the physical allocation order.
        state=SequenceState(str(i),16,blocks[::-1],length-1)
        items.append(BatchItem(state,[i+offset]))
    b,_=build_packed_batch(cache,items,torch.device("cuda"),include_graph_rows=True)
    assert b.packed_graph_metadata is not None
    return b


@pytest.mark.parametrize("size,width",[(1,64),(4,128),(8,256),(16,512),(32,256),(4,2048)])
@torch.inference_mode()
def test_fused_update_exact(monkeypatch,size,width):
    monkeypatch.setenv("ISOCLINE_INFER_PADDED_GRAPH","0")
    monkeypatch.setenv("ISOCLINE_INFER_REUSE_GRAPH_METADATA","1")
    g=BatchedDecodeGraphs(None,SimpleNamespace(graph_scratch_slots=0,bytes_per_token=1),"cuda")
    scratch=torch.arange(50000,50032,device="cuda")
    entry=g._new_entry(*prepare_padded_batch(batch([width]*size,1),size,width,scratch))
    ext=load_extension()
    def outputs():
        return (entry.batch.input_ids,entry.batch.positions,entry.batch.write_slots,
                entry.batch.last_indices,entry.slots,entry.valid)
    addresses=[x.data_ptr() for x in outputs()]
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for k,n in enumerate([size,max(1,size-1),1,size,max(1,size//2)]):
            b=batch([2+(i*31+k*47)%(width-1) for i in range(n)],20+k)
            ref,slots,valid=prepare_padded_batch(b,size,width,scratch)
            assert update_static_metadata(entry,b,scratch,fused_extension=ext)
            for actual,expected in zip(outputs(),(ref.input_ids,ref.positions,ref.write_slots,
                                      ref.last_indices,slots,valid)):
                assert torch.equal(actual,expected)
            assert addresses==[x.data_ptr() for x in outputs()]
    torch.cuda.current_stream().wait_stream(stream)


@torch.inference_mode()
def test_invalid_buffer_shape_rejected(monkeypatch):
    monkeypatch.setenv("ISOCLINE_INFER_PADDED_GRAPH","0")
    monkeypatch.setenv("ISOCLINE_INFER_REUSE_GRAPH_METADATA","1")
    g=BatchedDecodeGraphs(None,SimpleNamespace(graph_scratch_slots=0,bytes_per_token=1),"cuda")
    scratch=torch.arange(50000,50032,device="cuda")
    b=batch([16],1)
    entry=g._new_entry(*prepare_padded_batch(b,4,64,scratch))
    with pytest.raises(RuntimeError,match="scratch capacity"):
        load_extension().update(b.packed_graph_metadata,scratch[:0],entry.batch.input_ids,
            entry.batch.positions,entry.batch.write_slots,entry.batch.last_indices,
            entry.slots,entry.valid,1)
