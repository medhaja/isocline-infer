import pytest
import torch

from isocline_infer.models.attention_precision import stable_grouped_attention
from isocline_infer.models.attention import scaled_dot_product_attention, static_scaled_dot_product_attention
from isocline_infer.models.paged_attention import grouped_attention,vectorized_decode_attention
from isocline_infer.models.prefill_policy import packed_prefill_attention


DEVICES=["cpu","cuda"] if torch.cuda.is_available() else ["cpu"]


def outlier_inputs(device):
    q=torch.full((1,4,3,128),100.,device=device,dtype=torch.float16)
    k=torch.full((1,2,5,128),100.,device=device,dtype=torch.float16)
    v=torch.arange(1,6,device=device,dtype=torch.float16).reshape(1,1,5,1).expand_as(k).contiguous()
    return q,k,v


@pytest.mark.parametrize("device",DEVICES)
def test_fp16_raw_scores_overflow_but_fp32_is_finite(monkeypatch,device):
    q,k,v=outlier_inputs(device)
    monkeypatch.setenv("ISOCLINE_INFER_ATTENTION_PRECISION","legacy")
    assert not torch.isfinite(grouped_attention(q,k,v)).all()
    monkeypatch.setenv("ISOCLINE_INFER_ATTENTION_PRECISION","fp32")
    actual=grouped_attention(q,k,v)
    expected=torch.tensor([2.,2.5,3.],device=device,dtype=q.dtype).reshape(1,1,3,1).expand_as(actual)
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual,expected,atol=.002,rtol=0)
    for tile in (1,2,128):
        torch.testing.assert_close(stable_grouped_attention(q,k,v,tile=tile),expected,atol=.002,rtol=0)


@pytest.mark.parametrize("device",DEVICES)
def test_dense_and_static(monkeypatch,device):
    q,k,v=outlier_inputs(device)
    monkeypatch.setenv("ISOCLINE_INFER_ATTENTION_PRECISION","fp32")
    k=k.repeat_interleave(2,dim=1);v=v.repeat_interleave(2,dim=1)
    dense=scaled_dot_product_attention(q,k,v)
    expected=torch.tensor([2.,2.5,3.],device=device,dtype=q.dtype).reshape(1,1,3,1).expand_as(dense)
    torch.testing.assert_close(dense,expected,atol=.002,rtol=0)
    static=static_scaled_dot_product_attention(q,k,v,torch.tensor([0,2,4],device=device),
                                                torch.arange(5,device=device))
    expected=torch.tensor([1.,2.,3.],device=device,dtype=q.dtype).reshape(1,1,3,1).expand_as(static)
    torch.testing.assert_close(static,expected,atol=.002,rtol=0)


@pytest.mark.parametrize("device",DEVICES)
def test_vectorized_decode_mask(monkeypatch,device):
    monkeypatch.setenv("ISOCLINE_INFER_ATTENTION_PRECISION","fp32")
    q=torch.full((1,4,2,128),100.,dtype=torch.float16,device=device)
    k=torch.full((1,2,8,128),100.,dtype=torch.float16,device=device)
    v=torch.tensor([1,3,99,99,2,4,6,8],dtype=torch.float16,device=device).reshape(1,1,8,1).expand_as(k).contiguous()
    class Cache:
        def gather(self,layer,slots):return k,v
    mask=torch.tensor([[True,True,False,False],[True,True,True,True]],device=device)
    actual=vectorized_decode_attention(q,Cache(),0,(torch.arange(8,device=device),mask))
    expected=torch.tensor([2.,5.],device=device,dtype=q.dtype).reshape(1,1,2,1).expand_as(actual)
    torch.testing.assert_close(actual,expected,atol=.002,rtol=0)


def test_fp32_policy_overrides_fused_and_does_not_sanitize(monkeypatch):
    monkeypatch.setenv("ISOCLINE_INFER_ATTENTION_PRECISION","fp32")
    q,k,v=outlier_inputs("cpu")
    a=grouped_attention(q,k,v)
    for mode in ("reference","auto","guarded","suffix","tiled"):
        b=packed_prefill_attention(q,k,v,object(),mode=mode)
        assert torch.equal(a,b)
    q[...,0,0]=float("nan")
    assert not torch.isfinite(grouped_attention(q,k,v)).all()


def test_default_unchanged(monkeypatch):
    monkeypatch.delenv("ISOCLINE_INFER_ATTENTION_PRECISION",raising=False)
    q,k,v=outlier_inputs("cpu")
    a=grouped_attention(q,k,v)
    monkeypatch.setenv("ISOCLINE_INFER_ATTENTION_PRECISION","legacy")
    b=grouped_attention(q,k,v)
    assert torch.equal(torch.isnan(a),torch.isnan(b))
    monkeypatch.setenv("ISOCLINE_INFER_ATTENTION_PRECISION","bad")
    with pytest.raises(ValueError):grouped_attention(q,k,v)


@pytest.mark.skipif(not torch.cuda.is_available(),reason="CUDA required")
@torch.inference_mode()
def test_fp32_precision_cuda_graph(monkeypatch):
    from isocline_infer.config import ModelConfig
    from isocline_infer.models.qwen import QwenForCausalLM
    from isocline_infer.engine.batch_executor import BatchedModelExecutor
    from isocline_infer.engine.batch import BatchItem
    monkeypatch.setenv("ISOCLINE_INFER_ATTENTION_PRECISION","fp32")
    monkeypatch.setenv("ISOCLINE_INFER_KV_CACHE_DTYPE","fp16")
    monkeypatch.setenv("ISOCLINE_INFER_BATCHED_GRAPH","1")
    monkeypatch.setenv("ISOCLINE_INFER_PADDED_GRAPH","1")
    monkeypatch.setenv("ISOCLINE_INFER_GRAPH_GREEDY","1")
    monkeypatch.setenv("ISOCLINE_INFER_VECTORIZED_DECODE","1")
    monkeypatch.setenv("ISOCLINE_INFER_MAX_DECODE_GRAPHS","4")
    torch.manual_seed(43)
    cfg=ModelConfig(vocab_size=128,hidden_size=256,intermediate_size=384,
                    num_hidden_layers=2,num_attention_heads=2,num_key_value_heads=1,
                    max_position_embeddings=512)
    model=QwenForCausalLM(cfg).cuda().half().eval().requires_grad_(False)
    ex=BatchedModelExecutor(model,num_blocks=32,block_size=16)
    def run():
        a,b=(ex.create_request(x) for x in ("a","b"))
        outputs=[]
        try:
            for items in [[BatchItem(a,[1,2,3,4]),BatchItem(b,[5,6])],
                          [BatchItem(a,[7]),BatchItem(b,[8])],
                          [BatchItem(a,[9]),BatchItem(b,[10])]]:
                logits=ex.execute_batch(items,greedy=False)
                assert torch.isfinite(logits).all()
                outputs.append(logits.clone())
            return torch.cat(outputs)
        finally:
            ex.release_request(a);ex.release_request(b);ex.clear_prefix_cache()
            ex.cache.allocator.check_invariants()
            assert ex.cache.allocator.num_free==32
    first=run()
    capture=ex.decode_graphs.captures
    assert capture>0
    again=run()
    assert ex.decode_graphs.captures==capture
    assert ex.decode_graphs.replays>0
    torch.testing.assert_close(first,again,atol=0,rtol=0)
