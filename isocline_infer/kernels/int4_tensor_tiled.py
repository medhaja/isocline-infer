"""Opt-in multi-fragment W4A16 WMMA GEMM experiment. No dispatch changes."""
import os
import shutil
import sys
from functools import lru_cache
from pathlib import Path

import torch
import torch.utils.cpp_extension as ce

_DLL_HANDLES = []


@lru_cache(maxsize=1)
def load_extension():
    original = ce.subprocess
    if os.name == "nt":
        # Avoid the previously observed malformed /link.exe command.
        cl = shutil.which("cl.exe")
        if not cl or not Path(cl).with_name("link.exe").is_file():
            raise RuntimeError("Set up the MSVC x64 environment (cl.exe and link.exe) first")
        compiler = str(Path(cl).resolve())
        dirs = [Path(torch.__file__).parent / "lib", Path(sys.prefix) / "Library" / "bin"]
        if ce.CUDA_HOME:
            dirs.append(Path(ce.CUDA_HOME) / "bin")
        for directory in dirs:
            if directory.is_dir():
                _DLL_HANDLES.append(os.add_dll_directory(str(directory)))

        class CompilerProxy:
            def __getattr__(self, name):
                return getattr(original, name)

            def check_output(self, args, *pos, **kwargs):
                if isinstance(args, (tuple, list)) and [str(v).lower() for v in args] == ["where", "cl"]:
                    value = compiler + "\r\n"
                    return value if kwargs.get("text") or kwargs.get("universal_newlines") or kwargs.get("encoding") else value.encode("utf-8")
                return original.check_output(args, *pos, **kwargs)

        ce.subprocess = CompilerProxy()
    root = Path(__file__).resolve().parent
    try:
        return ce.load(
            name="isocline_infer_int4_tensor_tiled_m1",
            sources=[str(root / "int4_tensor_tiled.cpp"), str(root / "int4_tensor_tiled.cu")],
            extra_cflags=["/O2", "/std:c++20"] if os.name == "nt" else ["-O3", "-std=c++20"],
            extra_cuda_cflags=["-O3", "--fmad=false", "-std=c++20"],
            with_cuda=True, verbose=True,
        )
    finally:
        ce.subprocess = original


TILES = ("16x64", "32x32", "32x64", "16x128")

def forward(x, packed_weight, scales, group_size, bias=None, *, tile="32x64"):
    """FP16 x[...,K], packed uint8 [N,padded_K/2], FP32 [N,groups].

    Signed nibble order is low even, high odd. Inference-only; preload
    before graph capture. No value checks/synchronization in the hot path.
    """
    if tile not in TILES:
        raise ValueError("tile must be one of " + ", ".join(TILES))
    if type(group_size) is not int or group_size not in (32, 64, 128):
        raise ValueError("group_size must be 32, 64 or 128")
    if x.ndim < 1 or x.shape[-1] == 0 or packed_weight.ndim != 2:
        raise ValueError("invalid input shape")
    if not x.is_contiguous():
        raise ValueError("contiguous activation required")
    if not x.is_cuda:
        raise ValueError("CUDA activation required")
    if torch.is_grad_enabled() and any(t.requires_grad for t in (x, scales, bias) if t is not None):
        raise RuntimeError("native INT4 tensor tiled GEMM is inference-only")
    if not load_extension.cache_info().currsize:
        with torch.cuda.device(x.device):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("preload native INT4 extension before capture")
    if bias is None:
        bias = x.new_empty((0,))
    out = load_extension().forward(x.view(-1, x.shape[-1]), packed_weight, scales, bias, group_size, TILES.index(tile))
    return out.view(*x.shape[:-1], packed_weight.shape[0])


if __name__ == "__main__":
    load_extension()
    print("Isocline Infer V2-M1 INT4 tensor tiled GEMM built successfully")
