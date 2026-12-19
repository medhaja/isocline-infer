"""SmoothQuant-inspired activation smoothing, fixed alpha=0.5.

X W^T == (X / s) (W * s)^T in real arithmetic. We fuse inverse scaling
into the dynamic activation quantizer, preserve canonical FP16 weights,
and use deterministic independent synthetic calibration text at startup.
This is a small calibration smoke experiment, not validated PTQ coverage.
"""
from hashlib import sha256
import json
import torch

ALPHA=0.5
CALIBRATION=(
    "A technician checks electrical connections before replacing a damaged sensor in the workshop.",
    "Explain how a hash function maps an arbitrary byte string to a fixed length value.",
    "The captain inspected the equipment and reviewed the navigation charts before leaving port.",
    "An HTTP status code communicates whether a request succeeded, failed or requires another action.",
    "If a rectangle measures nine meters by four meters, its area is thirty-six square meters.",
    "Describe why batching small operations can improve utilization on a graphics processor.",
    "The gardener watered the young plants after noticing that the soil had become dry.",
    "A database transaction should either commit its related changes together or roll them back.",
    "def factorial(n):\n    return 1 if n <= 1 else n * factorial(n - 1)",
    "The research team recorded every measurement and documented changes in ambient temperature.",
    "Summarize the difference between a process, a thread, and an asynchronous task.",
    "The students compared two historical documents and discussed the reliability of their sources.",
    "A memory allocator tracks free and occupied regions and attempts to avoid fragmentation.",
    "Calculate the average of 12, 18, 21 and 29, showing the arithmetic.",
    "A musician practices scales slowly before attempting a complex performance at full tempo.",
    "The first stage parses the incoming JSON; the second validates its schema and the third stores the result.",
    "When designing a neural network, evaluate numerical stability, memory consumption and computation cost.",
    "Rainwater flowed from the sloping roof into a covered storage tank near the building.",
    "A triangle with equal sides has three interior angles of sixty degrees each.",
    "The scheduler chooses ready tasks, checks available capacity, and releases resources when a task finishes.",
    "Explain why cache locality matters when repeatedly reading a large matrix.",
    "A scientific explanation should distinguish observations, assumptions, estimates and measurements.",
    "The bicycle mechanic adjusted the brakes, tightened the chain, and checked the tire pressure.",
    "Write pseudocode for binary search on an ascending array and explain the termination condition.",
)


def smooth_scale(activation_max,weight_max,alpha=ALPHA):
    if activation_max.shape!=weight_max.shape or not 0<=alpha<=1:
        raise ValueError("Invalid smoothing geometry or alpha")
    a=activation_max.float().clamp_min(1e-5)
    w=weight_max.float().clamp_min(1e-5)
    if not bool((torch.isfinite(a)&torch.isfinite(w)).all().item()):
        raise ValueError("Nonfinite calibration peaks")
    # Normalize global scale (it cancels mathematically), clip extreme ratios.
    log_s=alpha*a.log()-(1-alpha)*w.log()
    return (log_s-log_s.mean()).exp().clamp(1/16,16).contiguous()


@torch.no_grad()
def column_max(weight):
    result=torch.zeros(weight.shape[1],device=weight.device,dtype=torch.float32)
    for start in range(0,weight.shape[0],4096):
        result=torch.maximum(result,weight[start:start+4096].float().abs().amax(dim=0))
    return result


@torch.no_grad()
def calibrate(model,model_path,mode):
    from isocline_infer.models.tokenizer import Tokenizer
    if mode not in ("smooth_head","smooth_mlp","smooth_combined"):
        raise ValueError("Unsupported smoothed mode")
    tok=Tokenizer(model_path)
    ids=[list(tok.encode_chat([{"role":"user","content":t}])) for t in CALIBRATION]
    ids += [list(tok.encode(t)) for t in CALIBRATION]
    if any(not row for row in ids):
        raise ValueError("Empty calibration sequence")
    maxima={}
    handles=[]
    weights={}
    base=mode.removeprefix("smooth_")
    def record(name,x):
        a=x.detach().float().reshape(-1,x.shape[-1]).abs().amax(dim=0)
        maxima[name]=torch.maximum(maxima[name],a) if name in maxima else a
    if base in ("mlp","combined"):
        for index,layer in enumerate(model.model.layers):
            m=layer.mlp
            for name,mod in ((f"{index}.gate_up",m.gate_proj),(f"{index}.down",m.down_proj)):
                handles.append(mod.register_forward_pre_hook(lambda mod,args,n=name:record(n,args[0])))
            weights[f"{index}.gate_up"]=(m.gate_proj.weight,m.up_proj.weight)
            weights[f"{index}.down"]=(m.down_proj.weight,)
    if base in ("head","combined"):
        weights["head"]=(model.lm_head.weight,)
    try:
        for row in ids:
            x=torch.tensor([row],device=model.lm_head.weight.device,dtype=torch.long)
            h=model.model(x)
            if "head" in weights:
                record("head",h)
    finally:
        for handle in handles:
            handle.remove()
    if set(maxima)!=set(weights):
        raise RuntimeError("Calibration missed projections")
    scales={}
    ranges={}
    for name,parts in weights.items():
        w=column_max(parts[0])
        for part in parts[1:]:
            w=torch.maximum(w,column_max(part))
        scales[name]=smooth_scale(maxima[name],w)
        s=scales[name]
        ranges[name]=dict(min=float(s.min().item()),max=float(s.max().item()))
    report=dict(alpha=ALPHA,sequences=len(ids),tokens=sum(map(len,ids)),
                calibration_sha256=sha256(json.dumps(ids,separators=(",",":")).encode()).hexdigest(),
                projections=len(scales),scale_ranges=ranges)
    return scales,report


def enable_smoothed_w8a8(model,model_path,mode):
    from isocline_infer.models.w8a8_model import enable_w8a8
    # No live graphs exist during calibration. Source weights remain unchanged.
    scales,report=calibrate(model,model_path,mode)
    size=enable_w8a8(model,mode,smoothing=scales)
    model.w8a8_calibration=report
    print("[Isocline Infer] W8A8 calibration: "+json.dumps(report),flush=True)
    return size
