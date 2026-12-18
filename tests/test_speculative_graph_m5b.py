import pytest
import torch

from isocline_infer.engine.batch import PackedBatch,BatchSegment
from isocline_infer.engine.batched_graph import classify_graph
from isocline_infer.engine.speculative_graph import expand_causal_query_rows,GraphSpeculativeExecutor
from isocline_infer.engine.speculative import GreedyRequest,SpeculativeGenerator
from isocline_infer.config import ModelConfig
from isocline_infer.models.qwen import QwenForCausalLM


def test_causal_metadata():
    # Two requests, disjoint physical locations, ragged proposal lengths.
    a=torch.tensor([3,7,9,14,15,22],dtype=torch.long)
    b=torch.tensor([37,38,39,40,41],dtype=torch.long)
    batch=PackedBatch(input_ids=torch.tensor([[2,3,4,5,6]]),
        positions=torch.tensor([3,4,5,3,4]),write_slots=torch.tensor([14,15,22,40,41]),
        last_indices=torch.arange(5),
        segments=[BatchSegment("a",0,3,3,a),BatchSegment("b",3,5,3,b)])
    original_ids=batch.input_ids
    assert classify_graph(batch,padded=True)[0] is None
    expanded=expand_causal_query_rows(batch)
    assert expanded.input_ids is original_ids
    assert classify_graph(expanded,padded=True)[0]==(8,64)
    assert [r.past_length for r in expanded.segments]==[3,4,5,3,4]
    assert [r.request_id for r in expanded.segments]==["a","a","a","b","b"]
    assert [r.read_slots.tolist() for r in expanded.segments]==[
        [3,7,9,14],[3,7,9,14,15],[3,7,9,14,15,22],
        [37,38,39,40],[37,38,39,40,41]]
    assert [r.read_slots[-1].item() for r in expanded.segments]==expanded.write_slots.tolist()

def test_bad_metadata_rejected_without_mutation():
    seg=BatchSegment("a",0,2,3,torch.arange(4))
    batch=PackedBatch(torch.tensor([[1,2]]),torch.arange(2),torch.arange(2),
                       torch.arange(2),[seg])
    with pytest.raises(ValueError):expand_causal_query_rows(batch)
    assert batch.segments==[seg]


CUDA=pytest.mark.skipif(not torch.cuda.is_available(),reason="CUDA required")
def make(monkeypatch,mode,graphs=True):
    monkeypatch.setenv("ISOCLINE_INFER_KV_CACHE_DTYPE",mode)
    monkeypatch.setenv("ISOCLINE_INFER_MIXED_KV_DECODE","native")
    monkeypatch.setenv("ISOCLINE_INFER_INT8_KV_DECODE","native")
    monkeypatch.setenv("ISOCLINE_INFER_BATCHED_GRAPH","1" if graphs else "0")
    monkeypatch.setenv("ISOCLINE_INFER_PADDED_GRAPH","1")
    monkeypatch.setenv("ISOCLINE_INFER_REUSE_GRAPH_METADATA","1")
    monkeypatch.setenv("ISOCLINE_INFER_MAX_DECODE_GRAPHS","8")
    monkeypatch.setenv("ISOCLINE_INFER_VECTORIZED_DECODE","1")
    torch.manual_seed(825)
    cfg=ModelConfig(vocab_size=128,hidden_size=256,intermediate_size=384,
        num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,max_position_embeddings=1024)
    model=QwenForCausalLM(cfg).cuda().half().eval().requires_grad_(False)
    return GraphSpeculativeExecutor(model,num_blocks=64,block_size=16)

@CUDA
@pytest.mark.parametrize("mode",["fp16","int8_g32","k8g8_v4a16"])
@torch.inference_mode()
def test_ragged_verification_and_replay(monkeypatch,mode):
    ex=make(monkeypatch,mode)
    a,b,c,d=[ex.create_request(i) for i in ("a","b","c","d")]
    pa=[1,2,3,4]*4+[5,6,7]
    pb=[8,9,10]*5+[11]
    ex.prefill_greedy([(a,pa),(b,pb),(c,pa),(d,pb)])
    # Reuse same graph bucket with changing inputs and positions, rejecting
    # some tokens each time to ensure no stale metadata or future attention.
    for step in range(3):
        ta=[12+step,20+step,30+step];tb=[40+step,50+step]
        pred=ex.verify_greedy([(a,ta),(b,tb)])
        ca=[];cb=[]
        for i in range(3):
            work=[(c,[ta[i]])]+([(d,[tb[i]])] if i<2 else [])
            out=ex.verify_greedy(work);ca+=out[0]
            if i<2:cb+=out[1]
        assert pred==[ca,cb]
        for state in (a,c):ex.truncate_after_verify(state,len(pa)+step+1)
        for state in (b,d):ex.truncate_after_verify(state,len(pb)+step+1)
    s=ex.speculative_stats()
    assert s["speculative_rounds"]==3 and s["speculative_graph_replays"]==3
    assert s["expanded_rounds"]==3
    assert ex.decode_graphs.metadata_reuse_updates>0
    for state in (a,b,c,d):ex.release_request(state)
    ex.clear_prefix_cache();ex.cache.allocator.check_invariants()
    assert ex.cache.allocator.num_free==64

@CUDA
@pytest.mark.parametrize("mode",["fp16","k8g8_v4a16"])
@torch.inference_mode()
def test_generation_and_cleanup(monkeypatch,mode):
    ex=make(monkeypatch,mode)
    req=[GreedyRequest("a",(1,2,3,1,2,3,1,2),12),
         GreedyRequest("b",(4,5,6,4,5,6,4,5),17)]
    base,_=SpeculativeGenerator(ex,max_draft=0).generate_many(req)
    spec,_=SpeculativeGenerator(ex,max_draft=4).generate_many(req)
    assert base==spec
    assert ex.cache.allocator.num_free==64 and not ex.cache.requests

@CUDA
@torch.inference_mode()
def test_long_context_fallback(monkeypatch):
    ex=make(monkeypatch,"fp16")
    s=ex.create_request("long")
    prompt=[1,2,3,4]*128
    ex.prefill_greedy([(s,prompt)])
    got=ex.verify_greedy([(s,[5,6])])
    assert len(got)==1 and len(got[0])==2
    assert ex.speculative_stats()["unexpanded_rounds"]==1
    assert ex.speculative_stats()["speculative_graph_fallbacks"]==1
    ex.release_request(s);assert ex.cache.allocator.num_free==64
