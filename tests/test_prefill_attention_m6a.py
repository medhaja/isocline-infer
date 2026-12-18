import pytest
import torch

from isocline_infer.models.paged_attention import grouped_attention
from isocline_infer.models.prefill_attention import (
    prefill_attention, tiled_prefill_attention, prefill_stats, reset_prefill_stats,
)


def inputs(q_len, k_len, *, device="cpu", dtype=torch.float32, heads=6, kv_heads=2, dim=32):
    torch.manual_seed(617)
    q = torch.randn(1, q_len, heads, dim, device=device, dtype=dtype).transpose(1, 2)
    k = torch.randn(1, k_len, kv_heads, dim, device=device, dtype=dtype).transpose(1, 2)
    v = torch.randn_like(k)
    return q, k, v


@pytest.mark.parametrize("q_len,k_len,tile", [
    (1,33,3), (7,7,3), (7,23,3), (17,17,8), (17,49,8), (33,65,16),
])
def test_tiled_right_aligned(q_len, k_len, tile):
    q,k,v = inputs(q_len,k_len)
    ref = grouped_attention(q,k,v)
    actual = tiled_prefill_attention(q,k,v,tile_size=tile)
    torch.testing.assert_close(actual,ref,atol=2e-6,rtol=2e-5)


@pytest.mark.parametrize("mode", ["reference","tiled","auto"])
def test_no_future_leak(mode):
    q = torch.zeros(1,4,5,8)
    k = torch.zeros(1,2,9,8)
    v = torch.arange(1,10,dtype=torch.float32).reshape(1,1,9,1).expand_as(k).clone()
    actual = prefill_attention(q,k,v,mode=mode)
    # Query rows correspond to positions 4..8. For zero Q/K, expected
    # arithmetic means over exactly the first 5..9 KV tokens.
    expected = torch.arange(3,5.5,.5).reshape(1,1,5,1).expand_as(actual)
    torch.testing.assert_close(actual,expected,atol=1e-6,rtol=1e-6)


def test_default_and_single_token_unchanged(monkeypatch):
    monkeypatch.delenv("ISOCLINE_INFER_PREFILL_ATTENTION",raising=False)
    q,k,v = inputs(7,12)
    assert torch.equal(prefill_attention(q,k,v),grouped_attention(q,k,v))
    monkeypatch.setenv("ISOCLINE_INFER_PREFILL_ATTENTION","auto")
    q,k,v = inputs(1,12)
    reset_prefill_stats(clear_choices=True)
    assert torch.equal(prefill_attention(q,k,v),grouped_attention(q,k,v))
    assert prefill_stats()["paths"] == {}


def test_invalid():
    q,k,v = inputs(8,9)
    with pytest.raises(ValueError):tiled_prefill_attention(q,k,v,tile_size=0)
    with pytest.raises(ValueError):prefill_attention(q,k,v,mode="invalid")
    with pytest.raises(ValueError):tiled_prefill_attention(q,k[...,:3,:],v[...,:3,:])


cuda = pytest.mark.skipif(not torch.cuda.is_available(),reason="CUDA required")


@cuda
@pytest.mark.parametrize("q_len,k_len", [(32,32),(128,128),(257,257),(64,137),(129,1025),(128,2048)])
@pytest.mark.parametrize("mode", ["auto","tiled"])
@torch.inference_mode()
def test_gpu_attention(q_len,k_len,mode):
    q,k,v = inputs(q_len,k_len,device="cuda",dtype=torch.float16,heads=14,dim=64)
    reference = grouped_attention(q,k,v)
    reset_prefill_stats(clear_choices=True)
    actual = prefill_attention(q,k,v,mode=mode)
    again = prefill_attention(q,k,v,mode=mode)
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual,reference,atol=.006,rtol=.035)
    torch.testing.assert_close(actual,again,atol=.001,rtol=.005)
    paths = prefill_stats()["paths"]
    assert sum(paths.values())==2
    assert len(paths)==1
    if mode=="tiled": assert paths=={"tiled_reference":2}


@cuda
@pytest.mark.parametrize("kv", ["fp16","int8_g32","k8g8_v4a16"])
@torch.inference_mode()
def test_packed_ragged_chunk_and_decode(monkeypatch,kv):
    from isocline_infer.config import ModelConfig
    from isocline_infer.engine.batch import BatchItem
    from isocline_infer.engine.batch_executor import BatchedModelExecutor
    from isocline_infer.models.qwen import QwenForCausalLM
    monkeypatch.setenv("ISOCLINE_INFER_KV_CACHE_DTYPE",kv)
    monkeypatch.setenv("ISOCLINE_INFER_INT8_KV_DECODE","native")
    monkeypatch.setenv("ISOCLINE_INFER_MIXED_KV_DECODE","native")
    monkeypatch.setenv("ISOCLINE_INFER_BATCHED_GRAPH","0")
    monkeypatch.setenv("ISOCLINE_INFER_VECTORIZED_DECODE","1")
    torch.manual_seed(618)
    cfg=ModelConfig(vocab_size=256,hidden_size=256,intermediate_size=384,
                    num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,
                    max_position_embeddings=512)
    model=QwenForCausalLM(cfg).cuda().half().eval().requires_grad_(False)
    ex=BatchedModelExecutor(model,num_blocks=64,block_size=16)
    def run(mode):
        monkeypatch.setenv("ISOCLINE_INFER_PREFILL_ATTENTION",mode)
        a,b,c=(ex.create_request(i) for i in ("a","b","c"))
        outputs=[]
        try:
            for items in [
                [(a,list(range(1,74))), (b,list(range(17,50)))],
                [(a,list(range(74,123))), (b,[50]), (c,list(range(10,76)))],
                [(a,[123]), (b,[51]), (c,[76])],
            ]:
                outputs.append(ex.execute_batch([BatchItem(s,t) for s,t in items]).float().clone())
            assert (a.length,b.length,c.length)==(123,35,67)
            return torch.cat(outputs)
        finally:
            for s in (a,b,c):ex.release_request(s)
            ex.clear_prefix_cache()
            ex.cache.allocator.check_invariants()
            assert ex.cache.allocator.num_free==64
    reference=run("reference")
    reset_prefill_stats(clear_choices=True)
    actual=run("auto")
    assert sum(prefill_stats()["paths"].values()) > 0
    assert torch.isfinite(actual).all()
    relative=(actual-reference).norm()/reference.norm().clamp_min(1e-6)
    assert relative.item() < (.04 if kv!="fp16" else .012)
    assert torch.equal(reference.argmax(-1),actual.argmax(-1))
