import os
import pytest
import torch

from isocline_infer.config import ModelConfig
from isocline_infer.engine.batch import BatchItem
from isocline_infer.engine.batch_executor import BatchedModelExecutor
from isocline_infer.models.qwen import QwenForCausalLM

pytestmark=pytest.mark.skipif(not torch.cuda.is_available(),reason="CUDA required")


def model(dtype=torch.float16):
    torch.manual_seed(123)
    cfg=ModelConfig(vocab_size=256,hidden_size=128,intermediate_size=256,
                   num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,
                   max_position_embeddings=512)
    return QwenForCausalLM(cfg).to("cuda",dtype=dtype).eval()


def setup(monkeypatch,packed,graphs):
    monkeypatch.setenv("ISOCLINE_INFER_PACKED_BATCH_METADATA",str(int(packed)))
    monkeypatch.setenv("ISOCLINE_INFER_BATCHED_GRAPH",str(int(graphs)))
    monkeypatch.setenv("ISOCLINE_INFER_PADDED_GRAPH","1")
    monkeypatch.setenv("ISOCLINE_INFER_REUSE_GRAPH_METADATA","1")
    monkeypatch.setenv("ISOCLINE_INFER_VECTORIZED_DECODE","1")
    monkeypatch.setenv("ISOCLINE_INFER_ATTENTION_PRECISION","legacy")
    monkeypatch.setenv("ISOCLINE_INFER_PREFILL_ATTENTION","reference")
    monkeypatch.setenv("ISOCLINE_INFER_KV_CACHE_DTYPE","fp16")


@torch.inference_mode()
def test_metadata_exact(monkeypatch):
    setup(monkeypatch,False,False)
    ex=BatchedModelExecutor(model(),num_blocks=32,block_size=16)
    a,b,c=(ex.create_request(i) for i in ("a","b","c"))
    try:
        ex.execute_batch([BatchItem(a,list(range(17))),BatchItem(b,list(range(10)))])
        ex.cache.reserve(a,1); ex.cache.reserve(b,8); ex.cache.reserve(c,33)
        items=[BatchItem(a,[2]),BatchItem(b,list(range(8))),BatchItem(c,list(range(33)))]
        ref=ex.build_batch(items)
        ex.packed_batch_metadata=True
        packed=ex.build_batch(items)
        for key in ("input_ids","positions","write_slots","last_indices"):
            assert torch.equal(getattr(ref,key),getattr(packed,key))
            assert getattr(packed,key).is_contiguous()
        for r,p in zip(ref.segments,packed.segments):
            assert (r.request_id,r.start,r.end,r.past_length)==(p.request_id,p.start,p.end,p.past_length)
            assert torch.equal(r.read_slots,p.read_slots)
            assert p.read_slots.is_contiguous()
        assert ex.packed_metadata_builds==1
    finally:
        for state in (a,b,c):
            if not state.closed: ex.release_request(state)
        ex.cache.allocator.check_invariants()
        assert ex.cache.allocator.num_free==32


@pytest.mark.parametrize("graphs",[False,True])
@torch.inference_mode()
def test_same_shape_logit_parity(monkeypatch,graphs):
    m=model()
    def run(packed,fused=False):
        setup(monkeypatch,packed,graphs)
        monkeypatch.setenv("ISOCLINE_INFER_FUSED_GRAPH_METADATA",str(int(fused)))
        ex=BatchedModelExecutor(m,num_blocks=64,block_size=16)
        assert ex.packed_batch_metadata==packed
        a,b,c=(ex.create_request(i) for i in ("a","b","c"))
        rows=[]
        try:
            for work in (
                [(a,list(range(17))),(b,list(range(31)))],
                [(a,[22]),(b,[23]),(c,list(range(13)))],
                [(a,[24]),(b,[25]),(c,[26])],
                [(a,[27]),(b,[28]),(c,[29])],
                [(b,[30]),(c,[31])],
            ):
                rows.append(ex.execute_batch([BatchItem(s,t) for s,t in work]).clone())
            if packed:
                assert ex.memory_stats()["packed_batch_metadata"]["builds"]==len(rows)
            if graphs:
                assert ex.decode_graphs.replays>=2
                if fused:
                    assert ex.decode_graphs.fused_metadata_updates==ex.decode_graphs.metadata_reuse_updates>0
            return rows
        finally:
            for state in (a,b,c):
                if not state.closed: ex.release_request(state)
            ex.cache.allocator.check_invariants()
            assert ex.cache.allocator.num_free==64
    ref=run(False); candidate=run(True)
    for a,b in zip(ref,candidate):
        torch.testing.assert_close(a,b,rtol=0,atol=0)
    if graphs:
        fused=run(True,True)
        for a,b in zip(candidate,fused):
            torch.testing.assert_close(a,b,rtol=0,atol=0)


def test_other_dtype_falls_back(monkeypatch):
    setup(monkeypatch,True,False)
    ex=BatchedModelExecutor(model(torch.float32),num_blocks=16,block_size=16)
    assert not ex.packed_batch_metadata
    assert "packed_batch_metadata" not in ex.memory_stats()
