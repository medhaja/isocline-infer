import pytest
import torch
from types import SimpleNamespace
from isocline_infer.engine.batch import BatchSegment, PackedBatch
from isocline_infer.engine.batched_graph import (BatchedDecodeGraphs, prepare_padded_batch,
                                            update_static_metadata)


def batch(lengths, offset, device):
    n = len(lengths)
    segments = [BatchSegment(str(i), i, i+1, l-1,
                 torch.arange(offset+i*512, offset+i*512+l, device=device))
                for i,l in enumerate(lengths)]
    return PackedBatch(torch.arange(offset,offset+n,device=device).view(1,n),
                       torch.tensor([l-1 for l in lengths],device=device),
                       torch.stack([s.read_slots[-1] for s in segments]),
                       torch.arange(n,device=device),segments)


@pytest.mark.parametrize('device',['cpu',pytest.param('cuda',marks=pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA required'))])
@pytest.mark.parametrize('size,width',[(1,64),(4,128),(8,512),(32,512)])
def test_inplace_metadata(monkeypatch,device,size,width):
    monkeypatch.setenv('ISOCLINE_INFER_PADDED_GRAPH','0')
    monkeypatch.setenv('ISOCLINE_INFER_REUSE_GRAPH_METADATA','1')
    g=BatchedDecodeGraphs(None,SimpleNamespace(graph_scratch_slots=0,bytes_per_token=1),device)
    scratch=torch.arange(50000,50032,device=device)
    first=batch([width]*size,10,device)
    entry=g._new_entry(*prepare_padded_batch(first,size,width,scratch))
    def tensors():
        return (entry.batch.input_ids,entry.batch.positions,entry.batch.write_slots,
                entry.batch.last_indices,entry.slots,entry.valid)
    addresses=[t.data_ptr() for t in tensors()]
    for k,n in enumerate([max(1,size-1),size,1,size,max(1,size//2)]):
        b=batch([2+(i*17+k*13)%(width-1) for i in range(n)],100+k*100,device)
        expected,slots,valid=prepare_padded_batch(b,size,width,scratch)
        update_static_metadata(entry,b,scratch)
        for actual,want in zip(tensors(),(expected.input_ids,expected.positions,
                expected.write_slots,expected.last_indices,slots,valid)):
            torch.testing.assert_close(actual,want,atol=0,rtol=0)
        assert [t.data_ptr() for t in tensors()]==addresses
        assert b.num_tokens==n
