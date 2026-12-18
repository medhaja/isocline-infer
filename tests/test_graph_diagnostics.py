import torch
from types import SimpleNamespace
from isocline_infer.engine.batch import BatchSegment, PackedBatch
from isocline_infer.engine.batched_graph import classify_graph, graph_key, BatchedDecodeGraphs


def batch(lengths):
    n = len(lengths)
    return PackedBatch(torch.zeros((1,n),dtype=torch.long), torch.zeros(n,dtype=torch.long),
                       torch.arange(n),torch.arange(n),
                       [BatchSegment(str(i),i,i+1,l-1,torch.arange(l)) for i,l in enumerate(lengths)])


def test_classification():
    for lengths, padded, expected in [
        ([40]*3,False,(None,'unsupported_batch_size')),
        ([40]*3,True,((4,64),None)),
        ([1],True,(None,'prefill_or_mixed')),
        ([513],True,(None,'unsupported_context_length')),
        ([2,129],True,(None,'context_padding_limit')),
        ([80]*2,False,((2,128),None)),
        ([],True,(None,'empty_batch')),
    ]:
        b = batch(lengths)
        assert classify_graph(b,padded)==expected
        assert graph_key(b,padded)==expected[0]
    b=batch([40]); b.segments[0].start=3; b.segments[0].end=4
    assert classify_graph(b,True)==(None,'invalid_metadata')


def test_fallback_counters(monkeypatch):
    monkeypatch.setenv('ISOCLINE_INFER_PADDED_GRAPH','0')
    monkeypatch.setenv('ISOCLINE_INFER_MAX_DECODE_GRAPHS','0')
    cache=SimpleNamespace(graph_scratch_slots=0,bytes_per_token=1)
    g=BatchedDecodeGraphs(None,cache,'cpu')
    assert g.try_forward(batch([40])) is None
    assert g.try_forward(batch([1])) is None
    assert g.try_forward(batch([40]*3)) is None
    stats=g.stats()
    assert stats['fallbacks']==3==sum(stats['fallback_reasons'].values())
    assert stats['registry_misses_by_key']=={'1x64':1}
    assert stats['memory_current'] is None
    assert stats['registry_size']==0
