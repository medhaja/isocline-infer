"""Standalone W8A16 GEMM V3 (Split-K). No model integration yet."""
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
            name="isocline_infer_int8_gemm_v3_splitk",
            sources=[str(root / "int8_gemm_splitk.cpp"), str(root / "int8_gemm_splitk.cu")],
            extra_cflags=["/O2", "/std:c++20"] if os.name == "nt" else ["-O3", "-std=c++20"],
            extra_cuda_cflags=["-O3", "--fmad=false", "-std=c++20"],
            with_cuda=True, verbose=True,
        )
    finally:
        ce.subprocess = original


def forward(x, qweight, scales, bias=None, *, split_k=0):
    """FP16 x[..., K], int8 qweight[N,K], FP32 scales[N], optional FP16 bias[N].

    Inputs must be contiguous; inference only. Build before graph capture.
    split_k=0: heuristic; 1..32: explicit split count (clamped to K tiles).
    """
    if type(split_k) is not int or not 0 <= split_k <= 32:
        raise ValueError("split_k must be an integer between 0 and 32")
    if x.ndim < 1 or qweight.ndim != 2 or x.shape[-1] != qweight.shape[1] or x.shape[-1] == 0:
        raise ValueError("invalid input shape")
    if not x.is_contiguous():
        raise ValueError("contiguous activation required")
    if torch.is_grad_enabled() and any(t.requires_grad for t in (x, scales, bias) if t is not None):
        raise RuntimeError("native INT8 GEMM is inference-only")
    if x.is_cuda and torch.cuda.is_current_stream_capturing() and not load_extension.cache_info().currsize:
        raise RuntimeError("preload native INT8 extension before capture")
    if bias is None:
        bias = x.new_empty((0,))
    out = load_extension().forward(x.view(-1, x.shape[-1]), qweight, scales, bias, split_k)
    return out.view(*x.shape[:-1], qweight.shape[0])


if __name__ == "__main__":
    load_extension()
    print("Isocline Infer native INT8 Split-K GEMM V3 built successfully")
