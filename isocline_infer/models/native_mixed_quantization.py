"""Explicit mixed precision startup path, using existing quantizers and native kernels."""
from dataclasses import dataclass
import os
import torch
from torch import nn
from isocline_infer.models.mixed_quantization import quantize_mixed_model
from isocline_infer.models.int4_quantization import Int4Linear, validate_group_size
from isocline_infer.models.quantization import Int8Linear
from isocline_infer.models.int4_native_model import NativeInt4Linear, prepare_int4_backend
from isocline_infer.models.native_mixed_policy import policy_for, projection_counts


@dataclass(frozen=True)
class MixedPlan:
    name: str
    policy: dict
    group_size: int
    device: torch.device
    int4_dispatch: object
    int8_backend: str


def prepare_native_mixed(device,dtype,*,name=None,int4_backend=None,int8_backend=None,profile_path=None):
    if name is None:
        name=os.environ.get("ISOCLINE_INFER_MIXED_POLICY","quality550")
    policy=policy_for(name)
    group_size=int(os.environ.get("ISOCLINE_INFER_INT4_GROUP_SIZE","64"))
    validate_group_size(group_size)
    if dtype!=torch.float16:
        raise ValueError("Mixed precision requires FP16 model weights")
    device=torch.device(device)
    if device.type=="cuda" and device.index is None:
        device=torch.device("cuda",torch.cuda.current_device())
    if int4_backend is None:
        int4_backend=os.environ.get("ISOCLINE_INFER_INT4_BACKEND","reference")
    if int8_backend is None:
        int8_backend=os.environ.get("ISOCLINE_INFER_INT8_BACKEND","reference")
    if int4_backend not in ("reference","adaptive") or int8_backend not in ("reference","adaptive"):
        raise ValueError("Unsupported mixed INT4/INT8 backend")
    if "int4" in policy.values():
        dispatch=prepare_int4_backend(device,dtype,group_size,backend=int4_backend,profile_path=profile_path)
    else:
        dispatch=None
    if "int8" in policy.values() and int8_backend=="adaptive":
        if device.type!="cuda" or not torch.cuda.is_available():
            raise ValueError("Adaptive mixed INT8 requires CUDA")
        with torch.cuda.device(device):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Initialize mixed INT8 before graph capture")
            from isocline_infer.kernels.int8_dispatch import prepare_adaptive
            if not prepare_adaptive(device.index):
                raise ValueError("Mixed INT8 adaptive backend unsupported on this GPU")
    return MixedPlan(name,policy,group_size,device,dispatch,int8_backend)


@torch.no_grad()
def activate_native_mixed(model,plan):
    """Upgrade reference quantized projections without changing packed storage."""
    targets=[]
    counts=projection_counts(plan.policy,len(model.model.layers))
    active={"int4":0,"int8":0}
    for layer in model.model.layers:
        for path,mode in plan.policy.items():
            parent_path,leaf=path.rsplit(".",1)
            parent=layer.get_submodule(parent_path)
            old=getattr(parent,leaf)
            if mode=="fp16":
                if not isinstance(old,nn.Linear) or old.weight.dtype!=torch.float16 or old.weight.device!=plan.device:
                    raise ValueError(f"Expected FP16 projection at {path}")
                continue
            if mode=="int4":
                if type(old) is not Int4Linear or old.group_size!=plan.group_size or old.packed_weight.device!=plan.device:
                    raise ValueError(f"Expected reference INT4 at {path}")
                if plan.int4_dispatch is not None:
                    targets.append((parent,leaf,NativeInt4Linear(old,plan.int4_dispatch)))
                    active["int4"]+=1
            elif mode=="int8":
                if (type(old) is not Int8Linear or old.qweight.device!=plan.device
                        or old.int8_backend!="reference"):
                    raise ValueError(f"Expected reference INT8 at {path}")
                if plan.int8_backend=="adaptive":
                    new=Int8Linear(old.qweight,old.scales,old.bias,backend="adaptive")
                    if new.int8_backend!="adaptive":
                        raise RuntimeError("Adaptive INT8 was requested but not activated")
                    targets.append((parent,leaf,new))
                    active["int8"]+=1
    for parent,leaf,new in targets:
        setattr(parent,leaf,new)
    for mode in ("int4","int8"):
        wanted=counts[mode] if (plan.int4_dispatch is not None if mode=="int4" else plan.int8_backend=="adaptive") else 0
        if active[mode]!=wanted:
            raise RuntimeError(f"Invalid native mixed activation count: {mode}")
    return active


@torch.no_grad()
def quantize_native_mixed_model(model,plan):
    report=quantize_mixed_model(model,plan.policy,plan.group_size)
    active=activate_native_mixed(model,plan)
    counts=projection_counts(plan.policy,len(model.model.layers))
    if report.counts!=counts:
        raise RuntimeError("Mixed precision projection count mismatch")
    print(f"[Isocline Infer] Mixed policy: {plan.name}; FP16={counts['fp16']}, INT8={counts['int8']}, INT4={counts['int4']}",flush=True)
    print(f"[Isocline Infer] Mixed native modules: INT8={active['int8']}/{counts['int8']}; INT4={active['int4']}/{counts['int4']}",flush=True)
    print(f"[Isocline Infer] Mixed projection storage: {report.original_bytes/2**20:.2f} -> {report.stored_bytes/2**20:.2f} MiB",flush=True)
    return report
