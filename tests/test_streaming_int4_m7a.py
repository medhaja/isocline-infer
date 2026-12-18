from dataclasses import asdict
import json

import pytest
import torch
from safetensors.torch import save_file

from isocline_infer.config import ModelConfig
from isocline_infer.memory.large_model_budget import plan_fp16_blocks, MiB
from isocline_infer.models.qwen import QwenForCausalLM
from isocline_infer.models.int4_quantization import Int4Linear
from isocline_infer.models.streaming_int4_loader import load_streaming_int4
from isocline_infer.models.weight_loader import load_model


def fixture_model(path,*,tied=True,explicit_head=False,bf16=False,shards=2):
    cfg=ModelConfig(vocab_size=97,hidden_size=256,intermediate_size=321,
                    num_hidden_layers=2,num_attention_heads=2,num_key_value_heads=1,
                    max_position_embeddings=256,tie_word_embeddings=tied)
    path.mkdir(exist_ok=True)
    (path/"config.json").write_text(json.dumps(dict(asdict(cfg),model_type="qwen2",
         architectures=["Qwen2ForCausalLM"],hidden_act="silu",use_sliding_window=False)))
    torch.manual_seed(711)
    model=QwenForCausalLM(cfg).to(torch.bfloat16 if bf16 else torch.float32)
    state={k:v.detach().contiguous().clone() for k,v in model.state_dict().items()
           if not (tied and not explicit_head and k=="lm_head.weight")}
    names=sorted(state)
    for i in range(shards):
        save_file({k:state[k] for k in names[i::shards]},
                  str(path/f"model-{i+1:05d}-of-{shards:05d}.safetensors"))
    return cfg,state


@pytest.mark.parametrize("tied,explicit_head,bf16,rows",[
    (True,False,False,17),(True,True,True,64),(False,False,True,257),
])
def test_exact_legacy_checkpoint(tmp_path,monkeypatch,tied,explicit_head,bf16,rows):
    cfg,_=fixture_model(tmp_path,tied=tied,explicit_head=explicit_head,bf16=bf16)
    monkeypatch.setenv("ISOCLINE_INFER_INT4_BACKEND","reference")
    monkeypatch.setenv("ISOCLINE_INFER_INT4_GROUP_SIZE","64")
    monkeypatch.setenv("ISOCLINE_INFER_INT4_LOAD_ROWS",str(rows))
    # Exercise public integrated route, not just helper.
    new=load_model(tmp_path,device="cpu",weight_quantization="int4_stream")
    old=load_model(tmp_path,device="cpu",weight_quantization="int4")
    assert new.config.head_dim==128
    assert len([m for m in new.modules() if isinstance(m,Int4Linear)])==14
    assert set(new.state_dict())==set(old.state_dict())
    for k,v in old.state_dict().items():
        assert torch.equal(v,new.state_dict()[k]),k
    assert (new.lm_head.weight is new.model.embed_tokens.weight)==tied
    assert not any(p.is_meta for p in new.parameters())
    assert not any(p.requires_grad for p in new.parameters())


@pytest.mark.parametrize("error",["missing","duplicate","shape","wrong_model","bad_tie","nonfinite"])
def test_source_validation(tmp_path,error):
    _,state=fixture_model(tmp_path,tied=True,explicit_head=error=="bad_tie",shards=1)
    shard=next(tmp_path.glob("*.safetensors"))
    cfg=tmp_path/"config.json"
    if error=="missing":state.pop("model.layers.0.self_attn.q_proj.weight")
    elif error=="duplicate":save_file({"model.norm.weight":state["model.norm.weight"].clone()},str(tmp_path/"model-extra.safetensors"))
    elif error=="shape":state["model.norm.weight"]=torch.ones(19)
    elif error=="wrong_model":
        raw=json.loads(cfg.read_text());raw["model_type"]="qwen3";cfg.write_text(json.dumps(raw))
    elif error=="bad_tie":state["lm_head.weight"][0,0]+=2
    elif error=="nonfinite":state["model.layers.0.self_attn.q_proj.weight"][0,0]=float("nan")
    save_file(state,str(shard))
    with pytest.raises(ValueError):load_streaming_int4(tmp_path,device="cpu",group_size=64,row_chunk=32,backend="reference")


def test_budget_geometry():
    cfg=ModelConfig(hidden_size=2048,num_attention_heads=16,num_key_value_heads=2,num_hidden_layers=36)
    p=plan_fp16_blocks(cfg,3*1024*MiB)
    assert p.bytes_per_token==36864
    assert p.num_blocks==256 and p.capacity_tokens==4096
    assert p.pool_bytes==144*MiB
    p=plan_fp16_blocks(cfg,900*MiB,target_tokens=4096,minimum_tokens=256,reserve_mib=800)
    assert p.capacity_tokens<4096 and p.capacity_tokens>=256
    assert p.pool_bytes+p.graph_scratch_tokens*p.bytes_per_token<=75*MiB
    with pytest.raises(MemoryError):plan_fp16_blocks(cfg,800*MiB,reserve_mib=800)


@pytest.mark.skipif(not torch.cuda.is_available(),reason="CUDA required")
@torch.inference_mode()
def test_gpu_stream_legacy_paged(tmp_path,monkeypatch):
    from isocline_infer.engine.batch import BatchItem
    from isocline_infer.engine.batch_executor import BatchedModelExecutor
    fixture_model(tmp_path,tied=True,bf16=True)
    monkeypatch.setenv("ISOCLINE_INFER_INT4_BACKEND","reference")
    monkeypatch.setenv("ISOCLINE_INFER_INT4_GROUP_SIZE","64")
    monkeypatch.setenv("ISOCLINE_INFER_INT4_LOAD_ROWS","31")
    monkeypatch.setenv("ISOCLINE_INFER_KV_CACHE_DTYPE","fp16")
    monkeypatch.setenv("ISOCLINE_INFER_BATCHED_GRAPH","0")
    monkeypatch.setenv("ISOCLINE_INFER_PREFILL_ATTENTION","reference")
    monkeypatch.setenv("ISOCLINE_INFER_VECTORIZED_DECODE","1")
    def run(mode):
        model=load_model(tmp_path,weight_quantization=mode)
        ex=BatchedModelExecutor(model,num_blocks=32,block_size=16)
        x=ex.create_request("x");y=ex.create_request("y")
        try:
            a=ex.execute_batch([BatchItem(x,list(range(1,40))),BatchItem(y,[1,2,3])]).float().cpu()
            b=ex.execute_batch([BatchItem(x,[40]),BatchItem(y,[4])]).float().cpu()
            return a,b
        finally:
            ex.release_request(x);ex.release_request(y);ex.clear_prefix_cache()
            assert ex.cache.allocator.num_free==32
    old=run("int4");new=run("int4_stream")
    for a,b in zip(old,new):torch.testing.assert_close(a,b,atol=0,rtol=0)
