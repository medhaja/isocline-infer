"""Lazy extension loading. Build during eager warmup, never during capture."""
from functools import lru_cache
from pathlib import Path
import torch

import os
import sys

from pathlib import Path
from torch.utils.cpp_extension import CUDA_HOME

_DLL_HANDLES = []

if os.name == "nt":
    dll_dirs = [
        Path(torch.__file__).parent / "lib",
        Path(sys.prefix) / "Library" / "bin",
    ]

    if CUDA_HOME:
        dll_dirs.append(Path(CUDA_HOME) / "bin")

    for directory in dll_dirs:
        if directory.is_dir():
            _DLL_HANDLES.append(
                os.add_dll_directory(str(directory))
            )

@lru_cache(maxsize=1)
def load_extension():
    from torch.utils.cpp_extension import load
    root = Path(__file__).resolve().parent
    return load(name="isocline_infer_rmsnorm_v1",
                sources=[str(root / "rmsnorm.cpp"), str(root / "rmsnorm.cu")],
                extra_cuda_cflags=["-O3", "--fmad=false"],
                verbose=True)


def fused_rmsnorm(x, weight, eps=1e-6):
    if torch.cuda.is_current_stream_capturing() and not load_extension.cache_info().currsize:
        raise RuntimeError("Warm up fused RMSNorm before CUDA Graph capture")
    return load_extension().forward(x, weight, eps)


if __name__ == "__main__":
    load_extension()
    print("Isocline Infer RMSNorm extension built successfully")
