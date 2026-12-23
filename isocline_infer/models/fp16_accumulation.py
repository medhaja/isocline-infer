"""Opt-in FP16 accumulation for selected cuBLAS projections (Ampere or newer).

By default cuBLAS accumulates FP16 GEMMs in FP32. The PyTorch flag below asks
for FP16 accumulation, which tensor cores run faster but which can lose
precision or overflow on long dot products. It is therefore scoped to chosen
projections, never set globally.

cuBLAS picks its kernel when a GEMM is submitted, so CUDA Graphs keep the
choice made during capture. Install before capturing any graph.
"""
from contextlib import contextmanager
import os

import torch

FLAG = "ISOCLINE_INFER_FP16_ACCUMULATION"

ATTENTION = ("q_proj", "k_proj", "v_proj", "o_proj")

# Cumulative, least risky first. down_proj sums 4,864 products per output.
TARGETS = {
    "off": (),
    "gate_up": ("gate_proj", "up_proj"),
    "attention": ("gate_proj", "up_proj", *ATTENTION),
    "head": ("gate_proj", "up_proj", *ATTENTION, "lm_head"),
    "all": ("gate_proj", "up_proj", *ATTENTION, "lm_head", "down_proj"),
}


def from_env():
    mode = os.environ.get(FLAG, "off")
    if mode not in TARGETS:
        raise ValueError(f"{FLAG} must be one of {', '.join(TARGETS)}")
    return mode


def available():
    return hasattr(torch.backends.cuda.matmul, "allow_fp16_accumulation")


@contextmanager
def _accumulate_fp16():
    matmul = torch.backends.cuda.matmul
    previous = matmul.allow_fp16_accumulation
    matmul.allow_fp16_accumulation = True
    try:
        yield
    finally:
        matmul.allow_fp16_accumulation = previous


def _wrap(forward):
    def scoped(x):
        with _accumulate_fp16():
            return forward(x)
    return scoped


def selected(model, mode):
    names = TARGETS[mode]
    return [(name, module) for name, module in model.named_modules()
            if name.rsplit(".", 1)[-1] in names]


def install(model, mode):
    """Wrap the chosen projections; return how many. Reversible via remove()."""
    if mode not in TARGETS:
        raise ValueError(f"Unknown FP16 accumulation mode: {mode}")
    if mode == "off":
        return 0
    if not available():
        raise RuntimeError("FP16 accumulation needs PyTorch 2.7 or newer")
    modules = [module for _, module in selected(model, mode)]
    if not modules:
        raise ValueError("No matching projections")
    for module in modules:
        if type(module) is not torch.nn.Linear or module.weight.dtype != torch.float16:
            raise ValueError("FP16 accumulation needs unquantized FP16 projections")
        if "forward" in vars(module):
            raise ValueError("Projection forward is already overridden")
    for module in modules:
        module.forward = _wrap(module.forward)
        module._fp16_accumulation = True
    print(f"[Isocline Infer] FP16 accumulation: {mode} ({len(modules)} projections)",
          flush=True)
    return len(modules)


def remove(model):
    for module in model.modules():
        if vars(module).pop("_fp16_accumulation", False):
            del module.forward


@contextmanager
def scoped(model, mode):
    install(model, mode)
    try:
        yield
    finally:
        remove(model)
