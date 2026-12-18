import pytest
import torch

from isocline_infer.memory.paged_cache import PagedKVCache
from isocline_infer.models.paged_attention import grouped_attention
from isocline_infer.models.prefill_policy import (
    packed_prefill_attention, suffix_attention, policy_stats, reset_policy_stats,
)


def dense_stub():
    x=PagedKVCache.__new__(PagedKVCache)
    x.dtype=torch.float16
    return x


def inputs(q_len,k_len,device="cpu",dtype=torch.float32):
    torch.manual_seed(711)
    q=torch.randn(1,q_len,14,64,device=device,dtype=dtype).transpose(1,2)
    k=torch.randn(1,k_len,2,64,device=device,dtype=dtype).transpose(1,2)
    v=torch.randn_like(k)
    return q,k,v


@pytest.mark.parametrize("q_len,k_len",[(1,55),(15,37),(33,65),(129,265),(128,2049)])
def test_cpu_suffix(q_len,k_len):
    q,k,v=inputs(q_len,k_len)
    ref=grouped_attention(q,k,v)
    actual=suffix_attention(q,k,v)
    torch.testing.assert_close(actual,ref,atol=3e-6,rtol=3e-5)


@pytest.mark.parametrize("q_len,k_len",[(32,32),(32,97),(129,257)])
def test_guard_uses_actual_cache_type(monkeypatch,q_len,k_len):
    class Compressed(PagedKVCache):pass
    cache=Compressed.__new__(Compressed)
    cache.dtype=torch.float16 # compressed cache still exposes compute dtype
    monkeypatch.setenv("ISOCLINE_INFER_KV_CACHE_DTYPE","fp16")
    q,k,v=inputs(q_len,k_len)
    reset_policy_stats(clear_choices=True)
    ref=grouped_attention(q,k,v)
    assert torch.equal(packed_prefill_attention(q,k,v,cache,mode="guarded"),ref)
    assert policy_stats()["paths"]=={"guarded_cache_reference":1}
    monkeypatch.setenv("ISOCLINE_INFER_KV_CACHE_DTYPE","k8g8_v4a16")
    reset_policy_stats(clear_choices=True)
    actual=packed_prefill_attention(q,k,v,dense_stub(),mode="guarded")
    torch.testing.assert_close(actual,ref,atol=3e-6,rtol=3e-5)
    assert "guarded_cache_reference" not in policy_stats()["paths"]


def test_default_and_single_token(monkeypatch):
    monkeypatch.delenv("ISOCLINE_INFER_PREFILL_ATTENTION",raising=False)
    q,k,v=inputs(32,65)
    reset_policy_stats()
    assert torch.equal(packed_prefill_attention(q,k,v,dense_stub()),grouped_attention(q,k,v))
    q,k,v=inputs(1,65)
    monkeypatch.setenv("ISOCLINE_INFER_PREFILL_ATTENTION","guarded")
    assert torch.equal(packed_prefill_attention(q,k,v,dense_stub()),grouped_attention(q,k,v))
    assert policy_stats()["paths"]=={}


cuda=pytest.mark.skipif(not torch.cuda.is_available(),reason="CUDA required")


@cuda
@pytest.mark.parametrize("q_len,k_len",[(32,65),(64,137),(128,641),(129,1025),(128,2048),(256,4093)])
@torch.inference_mode()
def test_cuda_suffix(q_len,k_len):
    q,k,v=inputs(q_len,k_len,"cuda",torch.float16)
    ref=grouped_attention(q,k,v)
    reset_policy_stats(clear_choices=True)
    actual=suffix_attention(q,k,v)
    again=suffix_attention(q,k,v)
    torch.testing.assert_close(actual,ref,atol=.006,rtol=.04)
    torch.testing.assert_close(actual,again,atol=.001,rtol=.005)
    paths=policy_stats()["paths"]
    assert sum(paths.values())==2
    assert len(paths)==1


@cuda
@torch.inference_mode()
def test_cuda_suffix_no_future_leak():
    q=torch.zeros(1,14,64,64,device="cuda",dtype=torch.float16)
    k=torch.zeros(1,2,97,64,device="cuda",dtype=torch.float16)
    v=torch.arange(1,98,device="cuda",dtype=torch.float16).reshape(1,1,97,1).expand_as(k).contiguous()
    # At indices 33..96, expected means are 17.5..49.0.
    expected=(torch.arange(34,98,device="cuda",dtype=torch.float16)+1).div(2)
    actual=suffix_attention(q,k,v)
    torch.testing.assert_close(actual,expected.reshape(1,1,64,1).expand_as(actual),atol=.04,rtol=.002)


@cuda
@pytest.mark.parametrize("kv",["fp16","int8_g32","k8g8_v4a16"])
@torch.inference_mode()
def test_guarded_packed_cache(monkeypatch,kv):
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
    reset_policy_stats(clear_choices=True)
    actual=run("guarded")
    paths=policy_stats()["paths"]
    assert sum(paths.values())>0
    if kv!="fp16":
        assert set(paths)=={"guarded_cache_reference"}
        assert torch.equal(actual,reference)
    else:
        assert "guarded_cache_reference" not in paths
        relative=(actual-reference).norm()/reference.norm().clamp_min(1e-6)
        assert relative.item()<.012
        assert torch.equal(actual.argmax(-1),reference.argmax(-1))
