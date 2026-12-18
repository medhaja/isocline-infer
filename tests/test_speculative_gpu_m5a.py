import pytest
import torch
from isocline_infer.config import ModelConfig
from isocline_infer.models.qwen import QwenForCausalLM
from isocline_infer.engine.speculative_executor import SpeculativeExecutor
from isocline_infer.engine.speculative import GreedyRequest,SpeculativeGenerator

pytestmark=pytest.mark.skipif(not torch.cuda.is_available(),reason="CUDA required")

def make(monkeypatch,mode,graph):
    monkeypatch.setenv("ISOCLINE_INFER_KV_CACHE_DTYPE",mode)
    monkeypatch.setenv("ISOCLINE_INFER_INT8_KV_DECODE","native")
    monkeypatch.setenv("ISOCLINE_INFER_MIXED_KV_DECODE","native")
    monkeypatch.setenv("ISOCLINE_INFER_BATCHED_GRAPH","1" if graph else "0")
    monkeypatch.setenv("ISOCLINE_INFER_PADDED_GRAPH","1")
    monkeypatch.setenv("ISOCLINE_INFER_VECTORIZED_DECODE","1")
    torch.manual_seed(724)
    cfg=ModelConfig(vocab_size=128,hidden_size=256,intermediate_size=384,
                    num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,
                    max_position_embeddings=512)
    model=QwenForCausalLM(cfg).cuda().half().eval().requires_grad_(False)
    return SpeculativeExecutor(model,num_blocks=64,block_size=16)

@pytest.mark.parametrize("mode",["fp16","int8_g32","k8g8_v4a16"])
@torch.inference_mode()
def test_multi_token_and_rollback(monkeypatch,mode):
    ex=make(monkeypatch,mode,False)
    a,b=ex.create_request("a"),ex.create_request("b")
    prompt=[1,2,3,4]*4+[5,6,7]
    assert len(ex.prefill_greedy([(a,prompt),(b,prompt)]))==2
    proposed=[8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24]
    actual=ex.verify_greedy([(a,proposed)])[0]
    expected=[]
    for t in proposed:expected.extend(ex.verify_greedy([(b,[t])])[0])
    assert actual==expected
    # Reject across a page boundary; next append must overwrite stale suffix.
    ex.truncate_after_verify(a,len(prompt)+2)
    ex.truncate_after_verify(b,len(prompt)+2)
    assert a.length==b.length==len(prompt)+2
    assert ex.verify_greedy([(a,[31,32,33])])==ex.verify_greedy([(b,[31,32,33])])
    ex.release_request(a);ex.release_request(b)
    ex.clear_prefix_cache()
    ex.cache.allocator.check_invariants()
    assert ex.cache.allocator.num_free==64

@pytest.mark.parametrize("graph",[False,True])
@torch.inference_mode()
def test_generation_parity(monkeypatch,graph):
    ex=make(monkeypatch,"fp16",graph)
    req=[GreedyRequest("a",(1,2,3,1,2,3,1,2),12),
         GreedyRequest("b",(4,5,6,4,5,6,4,5),17)]
    base,_=SpeculativeGenerator(ex,max_draft=0).generate_many(req)
    spec,_=SpeculativeGenerator(ex,max_draft=4).generate_many(req)
    assert base==spec
    if graph:assert ex.decode_graphs.replays>0
    assert ex.cache.allocator.num_free==64

@torch.inference_mode()
def test_fork_cow_and_rollback(monkeypatch):
    ex=make(monkeypatch,"k8g8_v4a16",False)
    parent=ex.create_request("parent")
    ex.prefill_greedy([(parent,[1,2,3,4,5,6,7])])
    before=[t.clone() for t in ex.cache._storage.buffers()]
    child=ex.fork_request(parent,"child")
    block=parent.block_table[0]
    ex.verify_greedy([(child,[8,9,10,11,12,13,14,15,16,17,18])])
    ex.truncate_after_verify(child,parent.length+1)
    assert parent.length==7 and child.length==8
    for a,b in zip(before,ex.cache._storage.buffers()):
        torch.testing.assert_close(a[:,block,:7],b[:,block,:7],rtol=0,atol=0)
    ex.release_request(child);ex.release_request(parent)
    ex.clear_prefix_cache();assert ex.cache.allocator.num_free==64
