"""Standalone native paged attention CUDA extension."""
import os
import sys
from functools import lru_cache
from pathlib import Path

import torch
from torch.utils.cpp_extension import CUDA_HOME, load

_DLL_HANDLES = []


@lru_cache(maxsize=1)
def load_extension():
    if os.name == "nt":
        dirs = [Path(torch.__file__).parent / "lib", Path(sys.prefix) / "Library" / "bin"]
        if CUDA_HOME:
            dirs.append(Path(CUDA_HOME) / "bin")
        for directory in dirs:
            if directory.is_dir():
                _DLL_HANDLES.append(os.add_dll_directory(str(directory)))

    root = Path(__file__).resolve().parent
    return load(
        name="isocline_infer_native_paged_attention_d128",
        sources=[str(root / "native_paged_attention_d128.cpp"), str(root / "native_paged_attention_d128.cu")],
        extra_cflags=["/O2", "/std:c++20"] if os.name == "nt" else ["-O3", "-std=c++20"],
        extra_cuda_cflags=["-O3", "--fmad=false", "-std=c++20"],
        with_cuda=True,
        verbose=True,
    )


if __name__ == "__main__":
    load_extension()
    print("Isocline Infer native paged attention D128 extension built successfully")
