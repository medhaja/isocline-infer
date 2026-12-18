import math
from types import SimpleNamespace
import pytest
import torch
from isocline_infer.engine.batch import BatchSegment, PackedBatch
from isocline_infer.engine.batched_graph import (classify_graph, graph_key,
    parse_context_padding_ratio, BatchedDecodeGraphs)


def batch(lengths):
    n = len(lengths)
    return PackedBatch(torch.zeros((1,n),dtype=torch.long), torch.zeros(n,dtype=torch.long),
                       torch.arange(n),torch.arange(n),
                       [BatchSegment(str(i),i,i+1,l-1,torch.arange(l)) for i,l in enumerate(lengths)])


def test_thresholds():
    b = batch([42,68,112,260])
    for ratio in (2,3,4):
        assert classify_graph(b, True, ratio) == (None, 'context_padding_limit')
    assert graph_key(b, True, 5) == (4,512)
    assert graph_key(b, True, math.inf) == (4,512)
    # Equality is allowed; the 64-wide bucket retains its original exemption.
    assert graph_key(batch([2,126]), True, 2) == (2,128)
    assert graph_key(batch([2,33]), True, 1) == (2,64)
    assert graph_key(batch([2,129]), True) is None
    assert graph_key(batch([2,129]), True, 4) == (2,256)


def test_other_guards_unchanged():
    for lengths,padded,reason in [([],True,'empty_batch'),([1],True,'prefill_or_mixed'),
                                  ([513],True,'unsupported_context_length'),([40]*3,False,'unsupported_batch_size')]:
        assert classify_graph(batch(lengths),padded,math.inf)==(None,reason)
    b=batch([40]); b.segments[0].start=3; b.segments[0].end=4
    assert classify_graph(b,True,math.inf)==(None,'invalid_metadata')


@pytest.mark.parametrize('value',['nan','-inf','0','0.99','-2','abc'])
def test_invalid_ratio(value):
    with pytest.raises(ValueError):
        parse_context_padding_ratio(value)


def test_config_and_counters(monkeypatch):
    monkeypatch.setenv('ISOCLINE_INFER_PADDED_GRAPH','0')
    monkeypatch.setenv('ISOCLINE_INFER_MAX_DECODE_GRAPHS','0')
    monkeypatch.delenv('ISOCLINE_INFER_MAX_CONTEXT_PADDING_RATIO',raising=False)
    cache=SimpleNamespace(graph_scratch_slots=0,bytes_per_token=1)
    g=BatchedDecodeGraphs(None,cache,'cpu')
    assert g.stats()['max_context_padding_ratio']==2.0
    assert g.try_forward(batch([2,129])) is None
    assert g.stats()['fallback_reasons']=={'context_padding_limit':1}
    monkeypatch.setenv('ISOCLINE_INFER_MAX_CONTEXT_PADDING_RATIO','inf')
    g=BatchedDecodeGraphs(None,cache,'cpu')
    assert g.stats()['max_context_padding_ratio']=='inf'
    assert g.try_forward(batch([2,129])) is None
    assert g.stats()['fallback_reasons']=={'registry_full':1}
