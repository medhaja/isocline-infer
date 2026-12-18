"""Roundtrip, strict integrity/layout validation, tied state and native reuse."""
from dataclasses import asdict
import json
import os
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file,save_file

from isocline_infer.config import ModelConfig
from isocline_infer.models.qwen import QwenForCausalLM
from isocline_infer.models.int4_calibration import convert_calibrated_model
from isocline_infer.models.int4_gptq import convert_gptq_model
from isocline_infer.models.int4_quantization import Int4Linear,quantize_model_int4
from isocline_infer.models.int4_native_model import NativeInt4Linear
from isocline_infer.models.quantization import Int8Linear
from isocline_infer.models.mixed_quantization import quantize_mixed_model
from isocline_infer.models.native_mixed_policy import PROJECTIONS
from isocline_infer.models.quantized_checkpoint import (
    MODES,WEIGHTS,MANIFEST,checkpoint_policy,load_quantized_checkpoint,
    save_quantized_checkpoint,activate_checkpoint_backends,sha256,
)
from isocline_infer.models.weight_loader import load_model


@pytest.fixture
def source(tmp_path,monkeypatch):
    for flag in ("ISOCLINE_INFER_NATIVE_RMSNORM","ISOCLINE_INFER_FUSED_RESIDUAL_RMSNORM",
                 "ISOCLINE_INFER_FUSED_SWIGLU","ISOCLINE_INFER_NATIVE_PAGED_ATTENTION"):
        monkeypatch.setenv(flag,"0")
    monkeypatch.setenv("ISOCLINE_INFER_INT4_BACKEND","reference")
    monkeypatch.setenv("ISOCLINE_INFER_INT8_BACKEND","reference")
    monkeypatch.delenv("ISOCLINE_INFER_QUANTIZED_CHECKPOINT",raising=False)
    # hidden size is divisible by heads, but K is a partial INT4 group.
    config=ModelConfig(vocab_size=64,hidden_size=32,intermediate_size=80,
        num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,
        max_position_embeddings=128,tie_word_embeddings=True,eos_token_id=2)
    folder=tmp_path/"source_assets"
    folder.mkdir()
    (folder/"config.json").write_text(json.dumps(asdict(config)),encoding="utf-8")
    return folder,config


@torch.no_grad()
def build(source,mode,device="cpu"):
    torch.manual_seed(12)
    model=QwenForCausalLM(source[1]).to(device=device,dtype=torch.float16)
    model.tie_weights()
    model.eval().requires_grad_(False)
    if mode=="maxabs_int4":
        quantize_model_int4(model,64)
    elif mode=="activation_weighted":
        moments={(i,path):torch.ones(layer.get_submodule(path).in_features,device=device)
                 for i,layer in enumerate(model.model.layers) for path in PROJECTIONS}
        convert_calibrated_model(model,moments,64)
    elif mode=="gptq_block":
        h={}
        for i,layer in enumerate(model.model.layers):
            for path in PROJECTIONS:
                k=layer.get_submodule(path).in_features
                h[i,path]=torch.eye(64).expand((k+63)//64,64,64).clone()
        convert_gptq_model(model,h,64,row_chunk=32)
    else:
        quantize_mixed_model(model,checkpoint_policy(mode),64)
    return model


def assert_state(a,b):
    aa,bb=a.state_dict(),b.state_dict()
    assert aa.keys()==bb.keys()
    for k in aa:
        assert aa[k].dtype==bb[k].dtype and torch.equal(aa[k],bb[k]),k
    assert b.lm_head.weight is b.model.embed_tokens.weight


@pytest.mark.parametrize("mode",MODES)
def test_reference_roundtrip(source,tmp_path,mode):
    model=build(source,mode)
    out=tmp_path/"packed"
    manifest=save_quantized_checkpoint(model,source[0],out,mode)
    assert manifest["mode"]==mode and manifest["group_size"]==64
    assert not list(out.glob("model*.safetensors"))
    loaded=load_model(out,device="cpu",dtype=torch.float16,weight_quantization="checkpoint")
    assert_state(model,loaded)
    m0=model.model.layers[0].self_attn.q_proj
    m1=loaded.model.layers[0].self_attn.q_proj
    x=torch.randn(2,32,dtype=torch.float16)
    torch.testing.assert_close(m0(x),m1(x),rtol=0,atol=0)


@pytest.fixture
def packed(source,tmp_path):
    model=build(source,"maxabs_int4")
    out=tmp_path/"packed"
    manifest=save_quantized_checkpoint(model,source[0],out,"maxabs_int4")
    return out,manifest,model


def test_external_assets_loader(packed,source,monkeypatch):
    out,_,original=packed
    monkeypatch.setenv("ISOCLINE_INFER_QUANTIZED_CHECKPOINT",str(out))
    monkeypatch.setenv("ISOCLINE_INFER_WEIGHT_QUANTIZATION","checkpoint")
    assert not list(source[0].glob("model*.safetensors"))
    model=load_model(source[0],device="cpu",dtype=torch.float16)
    assert_state(original,model)


def test_no_overwrite(packed,source):
    out,m,model=packed
    with pytest.raises(FileExistsError):
        save_quantized_checkpoint(model,source[0],out,"maxabs_int4")
    assert sha256(out/WEIGHTS)==m["weight_sha256"]


def test_asset_integrity(packed):
    out,_,_=packed
    with (out/"config.json").open("a",encoding="utf-8") as f:
        f.write(" ")
    with pytest.raises(ValueError,match="asset integrity"):
        load_quantized_checkpoint(out,device="cpu")


def test_source_asset_mismatch(packed,source):
    out,_,_=packed
    with (source[0]/"config.json").open("a",encoding="utf-8") as f:
        f.write(" ")
    with pytest.raises(ValueError,match="Source model asset"):
        load_quantized_checkpoint(out,assets_path=source[0],device="cpu")


def test_weight_checksum(packed):
    out,_,_=packed
    with (out/WEIGHTS).open("r+b") as f:
        f.seek(-1,os.SEEK_END)
        b=f.read(1);f.seek(-1,os.SEEK_END);f.write(bytes([b[0]^1]))
    with pytest.raises(ValueError,match="checksum"):
        load_quantized_checkpoint(out,device="cpu")


def test_missing_file(packed):
    out,_,_=packed
    (out/WEIGHTS).unlink()
    with pytest.raises(FileNotFoundError):
        load_quantized_checkpoint(out,device="cpu")


@pytest.mark.parametrize("field,value",[("format","unknown"),("group_size",32),("mode","unknown"),
                                         ("layers",999),("tensor_count",0)])
def test_bad_manifest(packed,field,value):
    out,m,_=packed
    m[field]=value
    (out/MANIFEST).write_text(json.dumps(m),encoding="utf-8")
    with pytest.raises(ValueError):
        load_quantized_checkpoint(out,device="cpu")


@pytest.mark.parametrize("problem",["missing","extra","dtype","shape","scale","nan","code","padding"])
def test_bad_tensors_with_recomputed_checksum(packed,problem):
    out,m,_=packed
    # Clone away from mmap before replacing the file on Windows.
    data={k:v.clone() for k,v in load_file(str(out/WEIGHTS)).items()}
    pk="model.layers.0.self_attn.q_proj.packed_weight"
    sc="model.layers.0.self_attn.q_proj.scales"
    if problem=="missing": data.pop(pk)
    if problem=="extra": data["unexpected"]=torch.ones(1,dtype=torch.float16)
    if problem=="dtype": data[pk]=data[pk].to(torch.int8)
    if problem=="shape": data[pk]=data[pk][:,:-1].contiguous()
    if problem=="scale": data[sc][0,0]=0
    if problem=="nan": data[sc][0,0]=float("nan")
    if problem=="code": data[pk][0,0]=8
    if problem=="padding": data[pk][0,-1]=1
    replacement=out/"replacement.safetensors"
    save_file(data,str(replacement))
    replacement.replace(out/WEIGHTS)
    m["weight_sha256"]=sha256(out/WEIGHTS)
    m["weight_bytes"]=(out/WEIGHTS).stat().st_size
    (out/MANIFEST).write_text(json.dumps(m),encoding="utf-8")
    with pytest.raises(ValueError):
        load_quantized_checkpoint(out,device="cpu")


def test_wrong_dtype(packed):
    with pytest.raises(ValueError,match="FP16"):
        load_quantized_checkpoint(packed[0],device="cpu",dtype=torch.float32)


@pytest.mark.skipif(not torch.cuda.is_available(),reason="CUDA required")
@pytest.mark.parametrize("mode",["gptq_block","quality550"])
@torch.no_grad()
def test_native_load_and_graph(source,tmp_path,mode,monkeypatch):
    model=build(source,mode,"cuda")
    out=tmp_path/"packed"
    save_quantized_checkpoint(model,source[0],out,mode)
    ref=load_quantized_checkpoint(out,device="cuda",int4_backend="reference",int8_backend="reference")
    native=load_quantized_checkpoint(out,device="cuda",int4_backend="adaptive",int8_backend="adaptive")
    assert_state(model,ref)
    assert_state(ref,native)
    assert any(isinstance(m,NativeInt4Linear) for m in native.modules())
    if mode=="quality550":
        assert all(m.int8_backend=="adaptive" for m in native.modules() if isinstance(m,Int8Linear))
    x=torch.randn(4,32,device="cuda",dtype=torch.float16)
    # q_proj + o_proj have matching shapes for both presets.
    def project(m):
        layer=m.model.layers[0]
        return layer.self_attn.o_proj(layer.self_attn.q_proj(x))
    torch.testing.assert_close(project(native),project(ref),atol=.008,rtol=.008)
    side=torch.cuda.Stream();side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3): project(native)
    torch.cuda.current_stream().wait_stream(side)
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        y=project(native)
    for _ in range(2):
        x.copy_(torch.randn_like(x))
        graph.replay()
        torch.testing.assert_close(y,project(ref),atol=.008,rtol=.008)
