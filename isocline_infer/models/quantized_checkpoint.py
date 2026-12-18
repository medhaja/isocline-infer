"""Isocline Infer v1 packed checkpoint format (not Hugging Face GPTQ/AWQ).

Self-contained config/tokenizer assets and safetensors (no pickle). Load
into a meta architecture, directly materializing packed buffers. No original
floating projection tensors, calibration statistics, or requantization.
"""
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

import torch
from torch import nn
from safetensors import safe_open
from safetensors.torch import save_file

from isocline_infer.config import ModelConfig
from isocline_infer.models.qwen import QwenForCausalLM
from isocline_infer.models.int4_quantization import Int4Linear, unpack_int4
from isocline_infer.models.quantization import Int8Linear
from isocline_infer.models.native_mixed_policy import PROJECTIONS, policy_for, projection_counts
from isocline_infer.models.int4_native_model import prepare_int4_backend
from isocline_infer.models.native_mixed_quantization import MixedPlan, activate_native_mixed

from isocline_infer.checkpoint_format import (
    FORMAT, WEIGHTS, MANIFEST, read_checkpoint_metadata, resolve_checkpoint_path,
)

GROUP = 64
MODES = ("maxabs_int4", "activation_weighted", "gptq_block", "quality550")
ASSETS = ("config.json", "tokenizer.json", "tokenizer_config.json",
          "special_tokens_map.json", "added_tokens.json", "generation_config.json",
          "vocab.json", "merges.txt", "chat_template.jinja", "tokenizer.model")


def checkpoint_policy(mode):
    if mode not in MODES:
        raise ValueError(f"Unsupported checkpoint quantizer: {mode!r}")
    if mode == "quality550":
        return policy_for(mode)
    return {p: "int4" for p in PROJECTIONS}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_projection_modules(model, policy):
    if not len(model.model.layers):
        raise ValueError("Empty decoder")
    for idx, layer in enumerate(model.model.layers):
        for path, mode in policy.items():
            m = layer.get_submodule(path)
            if mode == "int4":
                if not isinstance(m, Int4Linear) or m.group_size != GROUP:
                    raise ValueError(f"Expected packed group-64 INT4: {idx}.{path}")
            elif mode == "int8":
                if not isinstance(m, Int8Linear):
                    raise ValueError(f"Expected INT8: {idx}.{path}")
            elif not isinstance(m, nn.Linear):
                raise ValueError(f"Expected FP16 linear: {idx}.{path}")


def _check_tensor(t, shape, dtype, name):
    if t.shape != shape or t.dtype != dtype or t.is_meta:
        raise ValueError(f"Checkpoint tensor shape/dtype mismatch: {name}: "
                         f"{tuple(t.shape)}/{t.dtype} != {tuple(shape)}/{dtype}")
    if t.is_floating_point():
        if not torch.isfinite(t).all().item():
            raise ValueError(f"Nonfinite checkpoint tensor: {name}")
        if name.endswith(".scales") and not (t > 0).all().item():
            raise ValueError(f"Nonpositive scales: {name}")


def _check_packed(p, k, name):
    if ((p & 15) == 8).any().item() or ((p >> 4) == 8).any().item():
        raise ValueError(f"Invalid signed INT4 code -8: {name}")
    padded = p.shape[1]*2
    if padded > k:
        # Only unpack the final group, not the full projection.
        tail = unpack_int4(p[:, -GROUP//2:])
        if (tail[:, GROUP-(padded-k):] != 0).any().item():
            raise ValueError(f"Nonzero INT4 padding: {name}")


def _layout(model, policy):
    """Derive strict on-disk keys/shapes/dtypes from an original meta model."""
    expected = {k: (v.shape, torch.float16) for k,v in model.state_dict().items()}
    targets = []
    if not len(model.model.layers):
        raise ValueError("Empty decoder")
    for i, layer in enumerate(model.model.layers):
        for path, mode in policy.items():
            parent_path, leaf = path.rsplit(".",1)
            parent = layer.get_submodule(parent_path)
            m = getattr(parent, leaf)
            if not isinstance(m,nn.Linear):
                raise TypeError(f"Expected original linear: {i}.{path}")
            prefix = f"model.layers.{i}.{path}"
            if mode == "fp16":
                continue
            n,k = m.out_features,m.in_features
            expected.pop(prefix+".weight")
            if mode == "int4":
                groups = (k+GROUP-1)//GROUP
                expected[prefix+".packed_weight"] = (torch.Size((n,groups*GROUP//2)),torch.uint8)
                expected[prefix+".scales"] = (torch.Size((n,groups)),torch.float32)
            else:
                expected[prefix+".qweight"] = (torch.Size((n,k)),torch.int8)
                expected[prefix+".scales"] = (torch.Size((n,)),torch.float32)
            targets.append((parent,leaf,prefix,mode,k,m.bias is not None))
    if model.config.tie_word_embeddings:
        expected.pop("lm_head.weight")
    return expected,targets


@torch.no_grad()
def save_quantized_checkpoint(model, source_path, output_path, mode, *, calibration=None):
    """Write a complete new directory, never overwrite an existing checkpoint."""
    source, output = Path(source_path), Path(output_path)
    policy = checkpoint_policy(mode)
    _validate_projection_modules(model,policy)
    if output.exists():
        raise FileExistsError(f"Checkpoint directory exists: {output}")
    if not (source/"config.json").is_file():
        raise FileNotFoundError(source/"config.json")
    if model.config.tie_word_embeddings and model.lm_head.weight is not model.model.embed_tokens.weight:
        raise ValueError("Tied embedding alias is missing")
    # Verify exported names/shapes against a fresh architecture from source config.
    config = ModelConfig.from_pretrained(source)
    with torch.device("meta"):
        skeleton = QwenForCausalLM(config)
    expected, targets = _layout(skeleton,policy)
    state = model.state_dict()
    if model.config.tie_word_embeddings:
        state.pop("lm_head.weight")
    if set(expected) != set(state):
        raise ValueError("Export state keys do not match checkpoint architecture")
    tensors = {}
    for name,(shape,dtype) in expected.items():
        t=state[name].detach().to("cpu").contiguous()
        _check_tensor(t,shape,dtype,name)
        tensors[name]=t
    for _,_,prefix,kind,k,_ in targets:
        if kind == "int4":
            _check_packed(tensors[prefix+".packed_weight"],k,prefix)
        elif (tensors[prefix+".qweight"] == -128).any().item():
            raise ValueError(f"Invalid INT8 code -128: {prefix}")
    output.parent.mkdir(parents=True,exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix=".isocline_infer_tmp_",dir=output.parent))
    try:
        hashes={}
        for name in ASSETS:
            if (source/name).is_file():
                shutil.copy2(source/name,temp/name)
                hashes[name]=sha256(temp/name)
        save_file(tensors,str(temp/WEIGHTS),metadata={"format":FORMAT})
        manifest = {
            "format": FORMAT, "mode": mode, "group_size": GROUP,
            "layers": len(model.model.layers),
            "projection_counts": projection_counts(policy,len(model.model.layers)),
            "assets": hashes, "weight_sha256": sha256(temp/WEIGHTS),
            "weight_bytes": (temp/WEIGHTS).stat().st_size,
            "tensor_count":len(tensors), "calibration": calibration,
            "tie_word_embeddings": bool(model.config.tie_word_embeddings),
        }
        (temp/MANIFEST).write_text(json.dumps(manifest,indent=2,allow_nan=False),encoding="utf-8")
        if output.exists():
            raise FileExistsError(f"Checkpoint directory exists: {output}")
        temp.rename(output)
        return manifest
    finally:
        if temp.exists():
            shutil.rmtree(temp)


def _read_manifest(path, assets_path):
    m, weights = read_checkpoint_metadata(path)
    if not isinstance(m,dict) or m.get("format")!=FORMAT or m.get("group_size")!=GROUP:
        raise ValueError("Unsupported Isocline Infer checkpoint format/group size")
    policy=checkpoint_policy(m.get("mode"))
    assets=m.get("assets")
    if not isinstance(assets,dict) or "config.json" not in assets or not set(assets).issubset(ASSETS):
        raise ValueError("Invalid checkpoint asset manifest")
    for name,digest in assets.items():
        if not isinstance(digest,str) or sha256(path/name)!=digest:
            raise ValueError(f"Checkpoint asset integrity failed: {name}")
        if assets_path.resolve()!=path.resolve() and sha256(assets_path/name)!=digest:
            raise ValueError(f"Source model asset differs from checkpoint: {name}")
    # Reject missing or extra recognized assets on either side; tokenizer
    # behavior may otherwise differ even when some files match.
    for folder in (path,assets_path):
        if {n for n in ASSETS if (folder/n).is_file()} != set(assets):
            raise ValueError("Model asset filenames differ from checkpoint manifest")
    if weights.stat().st_size != m.get("weight_bytes"):
        raise ValueError("Checkpoint weight size mismatch")
    if sha256(weights) != m.get("weight_sha256"):
        raise ValueError("Checkpoint weight checksum mismatch")
    return m,policy


def _device(device):
    d=torch.device(device)
    if d.type=="cuda" and d.index is None:
        d=torch.device("cuda",torch.cuda.current_device())
    return d


@torch.no_grad()
def activate_checkpoint_backends(model, manifest, device, *, int4_backend=None,
                                 int8_backend=None, profile_path=None):
    """Wrap packed modules after load, sharing the exact existing buffers."""
    policy=checkpoint_policy(manifest["mode"])
    device=_device(device)
    if int4_backend is None:
        int4_backend=os.environ.get("ISOCLINE_INFER_INT4_BACKEND","reference")
    if int8_backend is None:
        int8_backend=os.environ.get("ISOCLINE_INFER_INT8_BACKEND","reference")
    if int4_backend not in ("reference","adaptive") or int8_backend not in ("reference","adaptive"):
        raise ValueError("Invalid checkpoint backend")
    dispatch=prepare_int4_backend(device,torch.float16,GROUP,backend=int4_backend,
                                  profile_path=profile_path)
    has8="int8" in policy.values()
    if has8 and int8_backend=="adaptive":
        if device.type!="cuda" or not torch.cuda.is_available():
            raise ValueError("Checkpoint adaptive INT8 requires CUDA")
        with torch.cuda.device(device):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Initialize checkpoint backend before capture")
            from isocline_infer.kernels.int8_dispatch import prepare_adaptive
            if not prepare_adaptive(device.index):
                raise ValueError("Checkpoint adaptive INT8 unsupported on GPU")
    plan=MixedPlan(manifest["mode"],policy,GROUP,device,dispatch,int8_backend)
    active=activate_native_mixed(model,plan)
    counts=projection_counts(policy,len(model.model.layers))
    print(f"[Isocline Infer] Packed checkpoint: {manifest['mode']}; "
          f"INT4={counts['int4']}, INT8={counts['int8']}, FP16={counts['fp16']}",flush=True)
    print(f"[Isocline Infer] Checkpoint native modules: INT4={active['int4']}/{counts['int4']}; "
          f"INT8={active['int8']}/{counts['int8']}",flush=True)
    return active


@torch.no_grad()
def load_quantized_checkpoint(checkpoint_path, *, assets_path=None, device="cuda",
                              dtype=torch.float16, int4_backend=None, int8_backend=None,
                              profile_path=None):
    """Load exact packed weights, validate layout, restore tied embeddings."""
    if dtype!=torch.float16:
        raise ValueError("Packed checkpoint v1 requires FP16 model dtype")
    path=resolve_checkpoint_path(checkpoint_path)
    assets_path=path if assets_path is None else Path(assets_path)
    device=_device(device)
    manifest,policy=_read_manifest(path,assets_path)
    _, weights = read_checkpoint_metadata(path)
    config=ModelConfig.from_pretrained(path)
    with torch.device("meta"):
        model=QwenForCausalLM(config)
    expected,targets=_layout(model,policy)
    counts=projection_counts(policy,len(model.model.layers))
    if (manifest.get("layers")!=len(model.model.layers) or
        manifest.get("projection_counts")!=counts or
        manifest.get("tensor_count")!=len(expected) or
        manifest.get("tie_word_embeddings") is not bool(config.tie_word_embeddings)):
        raise ValueError("Checkpoint architecture manifest mismatch")
    state={}
    with safe_open(str(weights),framework="pt",device="cpu") as f:
        if set(f.keys())!=set(expected):
            raise ValueError("Checkpoint tensor keys do not match architecture")
        checks = {prefix+".packed_weight": k for _,_,prefix,kind,k,_ in targets if kind=="int4"}
        for name,(shape,dt) in expected.items():
            cpu=f.get_tensor(name)
            _check_tensor(cpu,shape,dt,name)
            if name in checks:
                _check_packed(cpu,checks[name],name)
            if name.endswith(".qweight") and (cpu==-128).any().item():
                raise ValueError(f"Invalid INT8 code -128: {name}")
            state[name]=(cpu.clone() if device.type=="cpu" else cpu.to(device=device)).contiguous()
            del cpu
    for parent,leaf,prefix,kind,k,has_bias in targets:
        bias=state[prefix+".bias"] if has_bias else None
        if kind=="int4":
            new=Int4Linear(state[prefix+".packed_weight"],state[prefix+".scales"],k,GROUP,bias)
        else:
            new=Int8Linear(state[prefix+".qweight"],state[prefix+".scales"],bias,backend="reference")
        setattr(parent,leaf,new)
    if config.tie_word_embeddings:
        state["lm_head.weight"]=state["model.embed_tokens.weight"]
    model.load_state_dict(state,strict=True,assign=True)
    if config.tie_word_embeddings:
        model.tie_weights()
    if any(t.is_meta for t in model.parameters()) or any(t.is_meta for t in model.buffers()):
        raise RuntimeError("Unmaterialized tensors after checkpoint load")
    del state
    model.requires_grad_(False)
    model.eval()
    _validate_projection_modules(model,policy)
    activate_checkpoint_backends(model,manifest,device,int4_backend=int4_backend,
                                 int8_backend=int8_backend,profile_path=profile_path)
    return model
