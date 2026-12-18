"""Boundaries, eager fallback and actual long-context CUDA Graph replay."""
from types import SimpleNamespace

import pytest
import torch

from isocline_infer.engine.batch import BatchSegment, PackedBatch
from isocline_infer.engine.batched_graph import (
    BatchedDecodeGraphs, classify_graph, parse_context_buckets,
    parse_long_graph_batch,
)


def batch(lengths):
    n=len(lengths)
    return PackedBatch(
        torch.zeros((1,n),dtype=torch.long),torch.zeros(n,dtype=torch.long),
        torch.arange(n),torch.arange(n),
        [BatchSegment(str(i),i,i+1,l-1,torch.arange(l)) for i,l in enumerate(lengths)],
    )


@pytest.mark.parametrize("limit,expected",[
    ("512",(64,128,256,512)),("1024",(64,128,256,512,1024)),
    ("2048",(64,128,256,512,1024,2048))])
def test_buckets(limit,expected):
    assert parse_context_buckets(limit)==expected


@pytest.mark.parametrize("value",["0","513","4096","nan","1.5","",None])
def test_invalid_limits(value):
    with pytest.raises(ValueError):
        parse_context_buckets(value)


@pytest.mark.parametrize("value",["0","3","8","garbage",None])
def test_invalid_batch_cap(value):
    with pytest.raises(ValueError):
        parse_long_graph_batch(value)


@pytest.mark.parametrize("length,expected",[
    (512,512),(513,1024),(1024,1024),(1025,2048),(2048,2048),(2049,None)])
def test_boundaries(length,expected):
    result=classify_graph(batch([length]),context_buckets=parse_context_buckets("2048"))
    assert result==(((1,expected),None) if expected else (None,"unsupported_context_length"))


def test_legacy_and_batch_padding():
    assert classify_graph(batch([513]))==(None,"unsupported_context_length")
    kw=dict(context_buckets=parse_context_buckets("2048"),padded=True)
    assert classify_graph(batch([1100]*3),**kw)==((4,2048),None)
    assert classify_graph(batch([1100]*5),**kw)==(None,"long_context_batch_limit")
    assert classify_graph(batch([1100]*3),long_graph_max_batch=2,**kw)==(None,"long_context_batch_limit")
    assert classify_graph(batch([1100,4]),**kw)==(None,"context_padding_limit")
    assert classify_graph(batch([200]*8),**kw)==((8,256),None)


def test_instance_policy(monkeypatch):
    monkeypatch.setenv("ISOCLINE_INFER_PADDED_GRAPH","0")
    monkeypatch.setenv("ISOCLINE_INFER_MAX_DECODE_GRAPHS","0")
    monkeypatch.setenv("ISOCLINE_INFER_GRAPH_MAX_CONTEXT","2048")
    g=BatchedDecodeGraphs(None,SimpleNamespace(graph_scratch_slots=0,bytes_per_token=1),"cpu")
    monkeypatch.setenv("ISOCLINE_INFER_GRAPH_MAX_CONTEXT","512")
    assert g.try_forward(batch([1100])) is None
    assert g.stats()["registry_misses_by_key"]=={"1x2048":1}
    assert g.stats()["context_buckets"][-1]==2048
    assert g.try_forward(batch([2049])) is None
    assert g.stats()["fallback_reasons"]=={"registry_full":1,"unsupported_context_length":1}


@pytest.mark.skipif(not torch.cuda.is_available(),reason="CUDA required")
@pytest.mark.parametrize("precision",["legacy","fp32"])
@torch.inference_mode()
def test_long_graph_replay(monkeypatch,precision):
    from isocline_infer.config import ModelConfig
    from isocline_infer.models.qwen import QwenForCausalLM
    from isocline_infer.engine.batch_executor import BatchedModelExecutor
    from isocline_infer.engine.batch import BatchItem
    for k,v in dict(ISOCLINE_INFER_ATTENTION_PRECISION=precision,ISOCLINE_INFER_KV_CACHE_DTYPE="fp16",
                    ISOCLINE_INFER_BATCHED_GRAPH="1",ISOCLINE_INFER_PADDED_GRAPH="1",
                    ISOCLINE_INFER_GRAPH_GREEDY="1",ISOCLINE_INFER_REUSE_GRAPH_METADATA="1",
                    ISOCLINE_INFER_VECTORIZED_DECODE="1",ISOCLINE_INFER_MAX_DECODE_GRAPHS="4",
                    ISOCLINE_INFER_GRAPH_MAX_CONTEXT="2048",ISOCLINE_INFER_LONG_GRAPH_MAX_BATCH="4",
                    ISOCLINE_INFER_MAX_CONTEXT_PADDING_RATIO="2",ISOCLINE_INFER_PREFILL_ATTENTION="reference",
                    ISOCLINE_INFER_NATIVE_PAGED_ATTENTION="0",ISOCLINE_INFER_NATIVE_RMSNORM="0",
                    ISOCLINE_INFER_FUSED_RESIDUAL_RMSNORM="0",ISOCLINE_INFER_FUSED_SWIGLU="0").items():
        monkeypatch.setenv(k,v)
    torch.manual_seed(74)
    cfg=ModelConfig(vocab_size=128,hidden_size=256,intermediate_size=384,
                    num_hidden_layers=2,num_attention_heads=2,num_key_value_heads=1,
                    max_position_embeddings=4096)
    model=QwenForCausalLM(cfg).cuda().half().eval().requires_grad_(False)
    def run(ex):
        states=[ex.create_request(r) for r in ("a","b","c")]
        outputs=[]
        try:
            # Equal lengths stay below the context-padding limit.
            for i in range(0,1056,128):
                logits=ex.execute_batch([BatchItem(s,[(j+i+o)%128 for j in range(min(128,1056-i))])
                    for o,s in enumerate(states)],greedy=False)
                assert torch.isfinite(logits).all()
            for t in (7,8,9):
                logits=ex.execute_batch([BatchItem(s,[t+o]) for o,s in enumerate(states)],greedy=False)
                assert torch.isfinite(logits).all()
                outputs.append(logits.clone())
            return torch.cat(outputs)
        finally:
            for s in states:ex.release_request(s)
            ex.clear_prefix_cache()
            ex.cache.allocator.check_invariants()
            assert ex.cache.allocator.num_free==ex.cache.num_blocks
    monkeypatch.setenv("ISOCLINE_INFER_BATCHED_GRAPH","0")
    eager=BatchedModelExecutor(model,num_blocks=224,block_size=16)
    ref=run(eager)
    del eager
    monkeypatch.setenv("ISOCLINE_INFER_BATCHED_GRAPH","1")
    ex=BatchedModelExecutor(model,num_blocks=224,block_size=16)
    first=run(ex);capture=ex.decode_graphs.captures
    assert capture>0
    again=run(ex)
    assert ex.decode_graphs.captures==capture
    assert ex.decode_graphs.stats()["replays_by_key"]["4x2048"]>0
    torch.testing.assert_close(first,again,atol=0,rtol=0)
    torch.testing.assert_close(ref,first,atol=.02,rtol=.02)
    assert torch.equal(ref.argmax(-1),first.argmax(-1))
