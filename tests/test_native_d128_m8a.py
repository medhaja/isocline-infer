"""FP32 native D128 decode correctness, masking, and CUDA Graph safety."""
from types import SimpleNamespace
import math

import pytest
import torch


def reference(q,k,v,slots,valid):
    rows,width=valid.shape
    heads=q.shape[1]
    kv=k.shape[2]
    r=torch.where(valid,slots.reshape(rows,width),0).reshape(-1)
    kk=k.reshape(-1,kv,128)[r].reshape(rows,width,kv,128).permute(0,2,1,3)
    vv=v.reshape(-1,kv,128)[r].reshape(rows,width,kv,128).permute(0,2,1,3)
    qq=q.permute(2,1,0,3).reshape(rows,kv,heads//kv,1,128)
    scores=torch.einsum("bhgtd,bhsd->bhgts",qq.float(),kk.float())/math.sqrt(128)
    p=torch.softmax(scores.masked_fill(~valid[:,None,None,None,:],float("-inf")),dim=-1)
    o=torch.einsum("bhgts,bhsd->bhgtd",p,vv.float()).to(q.dtype)
    return o.reshape(rows,heads,1,128).permute(2,1,0,3)


def fixture(rows,width,heads,kv,scale=1.):
    torch.manual_seed(168+width+rows)
    k=torch.randn(160,16,kv,128,device="cuda",dtype=torch.float16)
    v=torch.randn_like(k)
    # Noncontiguous query head/request strides from a projection-like layout.
    q=(torch.randn(rows,heads,128,device="cuda",dtype=torch.float16)*scale).transpose(0,1).unsqueeze(0)
    k.mul_(scale)
    slots=torch.randint(0,k.shape[0]*k.shape[1],(rows,width),device="cuda",dtype=torch.long)
    lens=torch.tensor([max(1,width-i*max(1,width//(rows+1))) for i in range(rows)],device="cuda")
    valid=torch.arange(width,device="cuda")[None,:]<lens[:,None]
    slots.masked_fill_(~valid,-9999)
    return q,k,v,slots.flatten(),valid


@pytest.fixture(scope="module")
def kernel():
    if not torch.cuda.is_available():pytest.skip("CUDA required")
    from isocline_infer.kernels.native_paged_attention_d128 import load_extension
    torch.backends.cuda.matmul.allow_tf32=False
    return load_extension()


@pytest.mark.parametrize("rows,width,heads,kv",[
    (1,1,12,2),(1,63,12,2),(2,64,16,2),(3,65,12,2),(4,257,16,2),
    (1,511,16,2),(4,1024,12,2),(1,1155,16,2),(4,2048,16,2),(2,513,16,4),
    (8,1024,12,2),(32,128,16,2)])
@torch.inference_mode()
def test_accuracy(kernel,rows,width,heads,kv):
    q,k,v,slots,valid=fixture(rows,width,heads,kv)
    ref=reference(q,k,v,slots,valid)
    out=kernel.forward(q,k,v,slots,valid)
    assert out.shape==q.shape and out.dtype==q.dtype
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out,ref,atol=.002,rtol=.005)


@pytest.mark.parametrize("heads,kv",[(12,2),(16,2)])
@torch.inference_mode()
def test_outliers_no_fp16_score_overflow(kernel,heads,kv):
    q,k,v,slots,valid=fixture(4,1155,heads,kv,scale=300.)
    assert torch.isfinite(q).all() and torch.isfinite(k).all()
    # FP16 score output overflows; direct FP32 scores remain finite.
    qq=q[0,0,0].float()
    kk=k.reshape(-1,kv,128)[slots[0],0].float()
    assert (qq*kk).sum().abs()>65504 or (
        k.reshape(-1,kv,128)[:,0].float()@qq).abs().max()>65504
    out=kernel.forward(q,k,v,slots,valid)
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out,reference(q,k,v,slots,valid),atol=.004,rtol=.008)


@torch.inference_mode()
def test_invalid_metadata_is_not_sanitized(kernel):
    q,k,v,slots,valid=fixture(2,65,12,2)
    valid[0].zero_() # entire row empty
    slots[65]=k.shape[0]*k.shape[1] # invalid but marked valid
    out=kernel.forward(q,k,v,slots,valid)
    assert torch.isnan(out).all()
    q,k,v,slots,valid=fixture(1,16,12,2)
    q[0,0,0,0]=float("nan")
    out=kernel.forward(q,k,v,slots,valid)
    assert torch.isnan(out[0,0]).all()
    assert torch.isfinite(out[0,1:]).all()


@torch.inference_mode()
def test_graph_replay_changes_metadata(kernel):
    q,k,v,slots,valid=fixture(4,2048,12,2)
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):kernel.forward(q,k,v,slots,valid)
    torch.cuda.current_stream().wait_stream(stream)
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=stream):
        out=kernel.forward(q,k,v,slots,valid)
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(out,reference(q,k,v,slots,valid),atol=.002,rtol=.005)
    q2,_,_,s2,m2=fixture(4,2048,12,2)
    q.copy_(q2*0.75)
    slots.copy_(s2.roll(1).remainder(k.shape[0]*k.shape[1]))
    valid.copy_(m2.roll(1,dims=1))
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(out,reference(q,k,v,slots,valid),atol=.002,rtol=.005)


def test_dispatch_cpu_fallback(monkeypatch):
    from isocline_infer.models import native_decode as nd
    monkeypatch.setenv("ISOCLINE_INFER_ATTENTION_PRECISION","fp32")
    monkeypatch.setenv("ISOCLINE_INFER_NATIVE_PAGED_ATTENTION_D128","1")
    monkeypatch.setattr(nd,"vectorized_decode_attention",lambda *a:"fallback")
    q=torch.zeros(1,12,1,128,dtype=torch.float16)
    assert nd.decode_attention(q,None,0,(torch.zeros(1,dtype=torch.long),torch.ones(1,1,dtype=torch.bool)))=="fallback"


@torch.inference_mode()
def test_dispatch_policy(kernel,monkeypatch):
    from isocline_infer.models import native_decode as nd
    q,k,v,slots,valid=fixture(2,128,12,2)
    cache=SimpleNamespace(keys=k[None],values=v[None],kv_format="fp16")
    monkeypatch.setattr(nd,"_D128",kernel)
    monkeypatch.setattr(nd,"vectorized_decode_attention",lambda *args:"fallback")
    monkeypatch.setattr(nd,"NATIVE_PAGED_ATTENTION_ENABLED",False)
    monkeypatch.setenv("ISOCLINE_INFER_ATTENTION_PRECISION","fp32")
    monkeypatch.setenv("ISOCLINE_INFER_NATIVE_PAGED_ATTENTION_D128","0")
    assert nd.decode_attention(q,cache,0,(slots,valid))=="fallback"
    monkeypatch.setenv("ISOCLINE_INFER_NATIVE_PAGED_ATTENTION_D128","1")
    count=nd.d128_dispatch_calls()
    out=nd.decode_attention(q,cache,0,(slots,valid))
    assert nd.d128_dispatch_calls()==count+1
    torch.testing.assert_close(out,reference(q,k,v,slots,valid),atol=.002,rtol=.005)
    cache.kv_format="packed_kv"
    assert nd.decode_attention(q,cache,0,(slots,valid))=="fallback"
    cache.kv_format="fp16"
    monkeypatch.setenv("ISOCLINE_INFER_ATTENTION_PRECISION","legacy")
    assert nd.decode_attention(q,cache,0,(slots,valid))=="fallback"


@torch.inference_mode()
def test_model_graph_integration(kernel,monkeypatch):
    from isocline_infer.config import ModelConfig
    from isocline_infer.models.qwen import QwenForCausalLM
    from isocline_infer.models import native_decode as nd
    from isocline_infer.engine.batch_executor import BatchedModelExecutor
    from isocline_infer.engine.batch import BatchItem
    monkeypatch.setattr(nd,"_D128",kernel)
    for k,v in dict(ISOCLINE_INFER_ATTENTION_PRECISION="fp32",ISOCLINE_INFER_KV_CACHE_DTYPE="fp16",
                    ISOCLINE_INFER_BATCHED_GRAPH="1",ISOCLINE_INFER_PADDED_GRAPH="1",
                    ISOCLINE_INFER_GRAPH_GREEDY="1",ISOCLINE_INFER_REUSE_GRAPH_METADATA="1",
                    ISOCLINE_INFER_VECTORIZED_DECODE="1",ISOCLINE_INFER_MAX_DECODE_GRAPHS="4",
                    ISOCLINE_INFER_GRAPH_MAX_CONTEXT="2048",ISOCLINE_INFER_LONG_GRAPH_MAX_BATCH="4",
                    ISOCLINE_INFER_MAX_CONTEXT_PADDING_RATIO="2",ISOCLINE_INFER_PREFILL_ATTENTION="reference",
                    ISOCLINE_INFER_NATIVE_PAGED_ATTENTION="0",ISOCLINE_INFER_NATIVE_RMSNORM="0",
                    ISOCLINE_INFER_FUSED_RESIDUAL_RMSNORM="0",ISOCLINE_INFER_FUSED_SWIGLU="0").items():
        monkeypatch.setenv(k,v)
    torch.manual_seed(2028)
    cfg=ModelConfig(vocab_size=128,hidden_size=512,intermediate_size=768,
                    num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,
                    max_position_embeddings=4096)
    model=QwenForCausalLM(cfg).cuda().half().eval().requires_grad_(False)

    def run(ex):
        states=[ex.create_request(r) for r in ("a","b","c")]
        outputs=[]
        try:
            for start in range(0,1056,128):
                n=min(128,1056-start)
                ex.execute_batch([BatchItem(s,[(i+j+start)%128 for j in range(n)])
                                  for i,s in enumerate(states)],greedy=False)
            for t in (7,8,9):
                logits=ex.execute_batch([BatchItem(s,[t+i]) for i,s in enumerate(states)],greedy=False)
                assert torch.isfinite(logits).all()
                outputs.append(logits.clone())
            return torch.cat(outputs)
        finally:
            for s in states:ex.release_request(s)
            ex.clear_prefix_cache();ex.cache.allocator.check_invariants()
            assert ex.cache.allocator.num_free==ex.cache.num_blocks
    monkeypatch.setenv("ISOCLINE_INFER_NATIVE_PAGED_ATTENTION_D128","0")
    ref_ex=BatchedModelExecutor(model,num_blocks=224,block_size=16)
    ref=run(ref_ex)
    del ref_ex
    monkeypatch.setenv("ISOCLINE_INFER_NATIVE_PAGED_ATTENTION_D128","1")
    ex=BatchedModelExecutor(model,num_blocks=224,block_size=16)
    before=nd.d128_dispatch_calls()
    first=run(ex)
    assert nd.d128_dispatch_calls()>before
    captures=ex.decode_graphs.captures
    again=run(ex)
    assert captures>0 and ex.decode_graphs.captures==captures
    assert ex.decode_graphs.stats()["replays_by_key"]["4x2048"]>0
    torch.testing.assert_close(first,again,atol=0,rtol=0)
    torch.testing.assert_close(ref,first,atol=.025,rtol=.025)
    assert torch.equal(ref.argmax(-1),first.argmax(-1))
