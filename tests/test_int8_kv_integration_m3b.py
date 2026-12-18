"""Actual Isocline Infer paged cache allocator, prefix COW and batched model graphs."""
import pytest
import torch
from isocline_infer.config import ModelConfig
from isocline_infer.memory.paged_cache import PagedKVCache
from isocline_infer.memory.int8_paged_cache import Int8PagedKVCache,create_paged_cache
from isocline_infer.memory.prefix_cache import PrefixCache
from isocline_infer.engine.batch_executor import BatchedModelExecutor
from isocline_infer.engine.batch import BatchItem
from isocline_infer.models.qwen import QwenForCausalLM

pytestmark=pytest.mark.skipif(not torch.cuda.is_available(),reason="CUDA required")

def config():
    return ModelConfig(vocab_size=128,hidden_size=256,intermediate_size=512,
        num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,
        max_position_embeddings=256)

def test_default_and_memory(monkeypatch):
    monkeypatch.delenv("ISOCLINE_INFER_KV_CACHE_DTYPE",raising=False)
    c=create_paged_cache(config(),8,16,"cuda")
    assert type(c) is PagedKVCache
    monkeypatch.setenv("ISOCLINE_INFER_KV_CACHE_DTYPE","int8")
    x=create_paged_cache(config(),8,16,"cuda")
    assert isinstance(x,Int8PagedKVCache)
    assert x.memory_bytes/c.memory_bytes==.53125
    scratch=x.reserve_graph_scratch(17)
    assert scratch.tolist()==list(range(128,145))
    assert x.graph_scratch_slots==32 and x.allocator.num_free==8 and x.keys.shape[1]==10
    assert x.key_scales.shape==x.keys.shape[:-1]
    assert x._storage.memory_bytes==(8*16+32)*x.bytes_per_token
    with pytest.raises(ValueError):x.reserve_graph_scratch(1)
    monkeypatch.setenv("ISOCLINE_INFER_KV_CACHE_DTYPE","unknown")
    with pytest.raises(ValueError):create_paged_cache(config(),8,16,"cuda")

@torch.no_grad()
def test_prefix_fork_cow():
    c=Int8PagedKVCache(config(),8,16,"cuda")
    p=PrefixCache(c)
    parent=c.create_request("parent")
    c.reserve(parent,19);slots=c.slot_mapping(parent,0,19)
    for layer in range(c.config.num_hidden_layers):
        k=torch.randn(1,2,19,64,device="cuda",dtype=torch.float16)
        c.write(layer,slots,k,k*2)
    c.commit(parent,19)
    child=p.fork(parent,"child")
    old=parent.block_table[-1]
    assert p.needs_copy_on_write(child) and p.copy_on_write(child)
    new=child.block_table[-1]
    assert old!=new
    for t in c._storage.buffers():
        assert torch.equal(t[:,old,:3],t[:,new,:3])
    parent_before=[t[:,old,:3].clone() for t in c._storage.buffers()]
    # Write a child-only append; the parent still owns its original prefix.
    append=c.slot_mapping(child,19,1)
    z=torch.ones(1,2,1,64,device="cuda",dtype=torch.float16)
    c.write(0,append,z,z)
    c.commit(child,1)
    for buf,expected in zip(c._storage.buffers(),parent_before):
        assert torch.equal(buf[:,old,:3],expected)
    c.release_request(child);c.release_request(parent)
    assert c.allocator.num_free==8

@pytest.mark.parametrize("graphs",[False,True])
@torch.inference_mode()
def test_batched_model_parity_and_replay(monkeypatch,graphs):
    torch.manual_seed(836)
    cfg=config()
    m=QwenForCausalLM(cfg).eval().to("cuda",dtype=torch.float16)
    monkeypatch.setenv("ISOCLINE_INFER_BATCHED_GRAPH","1" if graphs else "0")
    monkeypatch.setenv("ISOCLINE_INFER_PADDED_GRAPH","1")
    monkeypatch.setenv("ISOCLINE_INFER_REUSE_GRAPH_METADATA","1")
    monkeypatch.setenv("ISOCLINE_INFER_MAX_CONTEXT_PADDING_RATIO","3")
    monkeypatch.setenv("ISOCLINE_INFER_MAX_DECODE_GRAPHS","6")
    monkeypatch.setenv("ISOCLINE_INFER_KV_CACHE_DTYPE","fp16")
    fp=BatchedModelExecutor(m,num_blocks=32,block_size=16)
    monkeypatch.setenv("ISOCLINE_INFER_KV_CACHE_DTYPE","int8")
    quant=BatchedModelExecutor(m,num_blocks=32,block_size=16)
    assert isinstance(quant.cache,Int8PagedKVCache)
    states=[[ex.create_request(f"r{i}") for i in range(3)] for ex in (fp,quant)]
    for t in range(5):
        tokens=([[1,2,3,4],[5,6,7],[8,9,10,11,12]] if t==0 else [[12+t],[17+t],[25+t]])
        logits=[]
        for ex,ss in zip((fp,quant),states):
            logits.append(ex.execute_batch([BatchItem(s,ids) for s,ids in zip(ss,tokens)]))
        # Relative quality gate for logits of a small randomly initialized model.
        assert torch.isfinite(logits[1]).all()
        err=(logits[1].float()-logits[0].float()).square().mean().sqrt()
        denom=logits[0].float().square().mean().sqrt().clamp_min(1e-6)
        assert (err/denom).item()<.04
    if graphs:
        assert quant.decode_graphs.captures>0 and quant.decode_graphs.replays>0
        assert quant.decode_graphs.padded_replays>0
    for ex,ss in zip((fp,quant),states):
        for s in ss:ex.release_request(s)
        ex.clear_prefix_cache()
        assert ex.cache.allocator.num_free==32
