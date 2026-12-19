"""Load a standard Qwen2 safetensors checkpoint directly into W4A16.

Only one bounded row chunk of floating projections is transferred at a time.
Reuse Isocline Infer's maxabs quantizer and native adaptive wrappers exactly.
"""
from contextlib import ExitStack
import json
import os
from pathlib import Path

import torch
from torch import nn
from safetensors import safe_open

from isocline_infer.config import ModelConfig
from isocline_infer.startup_trace import startup_event
from isocline_infer.models.qwen import QwenForCausalLM
from isocline_infer.models.int4_quantization import (
    Int4Linear, quantize_groupwise_int4, validate_group_size, _PROJECTIONS,
)
from isocline_infer.models.int4_native_model import prepare_int4_backend, enable_native_model_int4

_DTYPES=(torch.float16,torch.bfloat16,torch.float32)


def _check_config(path):
    raw=json.loads((Path(path)/"config.json").read_text(encoding="utf-8"))
    if raw.get("model_type")!="qwen2":
        raise ValueError("Streaming loader requires an unquantized Qwen2/Qwen2.5 checkpoint")
    if raw.get("architectures") not in (None,["Qwen2ForCausalLM"]):
        raise ValueError("Unsupported model architecture")
    if (raw.get("hidden_act","silu")!="silu" or raw.get("use_sliding_window",False)
            or raw.get("rope_scaling") is not None or raw.get("quantization_config") is not None
            or raw.get("use_mrope",False)):
        raise ValueError("Unsupported Qwen2 attention/quantization configuration")
    c=ModelConfig.from_pretrained(path)
    if (min(c.hidden_size,c.intermediate_size,c.num_hidden_layers,c.num_attention_heads,
            c.num_key_value_heads,c.vocab_size,c.max_position_embeddings)<=0
            or c.hidden_size%c.num_attention_heads or c.num_attention_heads%c.num_key_value_heads
            or c.head_dim%2 or raw.get("head_dim",c.head_dim)!=c.head_dim):
        raise ValueError("Invalid Qwen2 geometry")
    return c


def _read_rows(slice_,lo,hi,device,dtype):
    cpu=slice_[lo:hi]
    if cpu.dtype not in _DTYPES:raise ValueError("Expected floating source weights")
    # Materialize independent storage even when target is CPU. Cast to FP16
    # before quantization, matching the original load_model semantics.
    return cpu.to(device=device,dtype=dtype,copy=True).contiguous()


def _dense(slice_,shape,device,dtype,row_chunk):
    out=torch.empty(tuple(shape),device=device,dtype=dtype)
    for lo in range(0,shape[0],row_chunk):
        hi=min(lo+row_chunk,shape[0])
        rows=_read_rows(slice_,lo,hi,device,dtype)
        if not torch.isfinite(rows).all().item():raise ValueError("Nonfinite dense weight")
        out[lo:hi].copy_(rows)
        del rows
    return out


def _packed(slice_,shape,device,dtype,group_size,row_chunk):
    n,k=shape
    groups=(k+group_size-1)//group_size
    packed=torch.empty((n,groups*group_size//2),device=device,dtype=torch.uint8)
    scales=torch.empty((n,groups),device=device,dtype=torch.float32)
    for lo in range(0,n,row_chunk):
        hi=min(lo+row_chunk,n)
        rows=_read_rows(slice_,lo,hi,device,dtype)
        p,s=quantize_groupwise_int4(rows,group_size)
        packed[lo:hi].copy_(p)
        scales[lo:hi].copy_(s)
        del rows,p,s
    return packed,scales


def _index(files,expected,*,tied):
    names={}
    for f in files:
        for name in f.keys():
            if name not in expected:raise ValueError(f"Unexpected weight: {name}")
            if name in names:raise ValueError(f"Duplicate weight: {name}")
            tensor=f.get_slice(name)
            if tuple(tensor.get_shape())!=tuple(expected[name].shape):
                raise ValueError(f"Shape mismatch for {name}")
            names[name]=f
    required=set(expected)
    if tied:required.discard("lm_head.weight")
    missing=required-set(names)
    if missing:raise ValueError(f"Missing weights: {sorted(missing)}")
    return names


def _check_tied(names,shape,device,dtype,row_chunk):
    a=names["model.embed_tokens.weight"].get_slice("model.embed_tokens.weight")
    b=names["lm_head.weight"].get_slice("lm_head.weight")
    for lo in range(0,shape[0],row_chunk):
        hi=min(lo+row_chunk,shape[0])
        # Check in compute dtype on CPU, as the legacy loader does after cast.
        if not torch.equal(_read_rows(a,lo,hi,"cpu",dtype),_read_rows(b,lo,hi,"cpu",dtype)):
            raise ValueError("Tied weights are inconsistent")


@torch.no_grad()
def load_streaming_int4(model_path,device="cuda",dtype=torch.float16,*,
                        group_size=None,row_chunk=None,backend=None,profile_path=None):
    if dtype!=torch.float16:raise ValueError("Streaming W4A16 requires FP16 compute")
    if group_size is None:group_size=int(os.environ.get("ISOCLINE_INFER_INT4_GROUP_SIZE","64"))
    if row_chunk is None:row_chunk=int(os.environ.get("ISOCLINE_INFER_INT4_LOAD_ROWS","512"))
    validate_group_size(group_size)
    if type(row_chunk) is not int or not 1<=row_chunk<=4096:
        raise ValueError("INT4 load row chunk must be 1..4096")
    device=torch.device(device)
    if device.type=="cuda" and device.index is None:
        device=torch.device("cuda",torch.cuda.current_device())
    path=Path(model_path)
    startup_event("stream.config.begin", row_chunk=row_chunk, group_size=group_size)
    config=_check_config(path)
    paths=sorted(path.glob("model*.safetensors"))
    if not paths:raise FileNotFoundError("No Safetensors weight shards found")
    startup_event("stream.meta.begin", shards=len(paths), layers=config.num_hidden_layers)
    with torch.device("meta"):
        model=QwenForCausalLM(config)
    expected=model.state_dict()
    quant={}
    for i,layer in enumerate(model.model.layers):
        for projection in _PROJECTIONS:
            parent_path,leaf=projection.rsplit(".",1)
            parent=layer.get_submodule(parent_path)
            linear=getattr(parent,leaf)
            if not isinstance(linear,nn.Linear):raise ValueError("Expected Qwen2 linear projection")
            prefix=f"model.layers.{i}.{projection}"
            quant[prefix+".weight"]=(parent,leaf,prefix,linear.in_features,linear.bias is not None)
    # Validate complete source metadata before loading any model tensors.
    with ExitStack() as stack:
        startup_event("stream.shards.open")
        files=[stack.enter_context(safe_open(str(p),framework="pt",device="cpu")) for p in paths]
        names=_index(files,expected,tied=config.tie_word_embeddings)
        startup_event("stream.shards.indexed", tensors=len(names))
        if config.tie_word_embeddings and "lm_head.weight" in names:
            _check_tied(names,expected["model.embed_tokens.weight"].shape,device,dtype,row_chunk)
        startup_event("stream.dispatch.begin")
        dispatch=prepare_int4_backend(device,dtype,group_size,backend=backend,profile_path=profile_path)
        startup_event("stream.dispatch.end")
        dense={}
        consumed=set()
        # Quantize all decoder projections independently; retain packed buffers only.
        for name,(parent,leaf,prefix,k,has_bias) in quant.items():
            startup_event("stream.packed.begin", tensor=name, shape=list(expected[name].shape))
            p,s=_packed(names[name].get_slice(name),expected[name].shape,
                        device,dtype,group_size,row_chunk)
            bias_name=prefix+".bias"
            bias=_dense(names[bias_name].get_slice(bias_name),expected[bias_name].shape,
                        device,dtype,row_chunk) if has_bias else None
            setattr(parent,leaf,Int4Linear(p,s,k,group_size,bias))
            consumed.add(name)
            if has_bias:consumed.add(bias_name)
            del p,s,bias
            startup_event("stream.packed.end", tensor=name)
        for name in expected:
            if name in consumed or (config.tie_word_embeddings and name=="lm_head.weight"):
                continue
            startup_event("stream.dense.begin", tensor=name, shape=list(expected[name].shape))
            dense[name]=_dense(names[name].get_slice(name),expected[name].shape,
                               device,dtype,max(row_chunk,4096))
            startup_event("stream.dense.end", tensor=name)
        if config.tie_word_embeddings:
            dense["lm_head.weight"]=dense["model.embed_tokens.weight"]
        # Only packed buffers are absent from dense dict; all already materialized.
        expected_missing=set(model.state_dict())-set(dense)
        startup_event("stream.materialize.begin")
        result=model.load_state_dict(dense,strict=False,assign=True)
        if set(result.missing_keys)!=expected_missing or result.unexpected_keys:
            raise RuntimeError("Unexpected state materialization mismatch")
        if config.tie_word_embeddings:model.tie_weights()
        startup_event("stream.materialize.end")
    if any(t.is_meta for t in model.parameters()) or any(t.is_meta for t in model.buffers()):
        raise RuntimeError("Unmaterialized parameter or buffer")
    model.requires_grad_(False).eval()
    startup_event("stream.activate.begin")
    count=enable_native_model_int4(model,dispatch) if dispatch is not None else 0
    if dispatch is not None and count!=len(quant):raise RuntimeError("Native activation incomplete")
    startup_event("stream.ready", projections=len(quant), native=count)
    print(f"[Isocline Infer] Streaming INT4 load: {len(quant)} projections; native={count}; "
          f"group={group_size}; quantization rows/chunk={row_chunk}; shards={len(paths)}",flush=True)
    return model
