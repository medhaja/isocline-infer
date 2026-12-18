"""Native K8/V4 mixed KV write, gather and fused decode."""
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
            name="isocline_infer_mixed_kv_m4c",
            sources=[str(root / "mixed_kv_native.cpp"), str(root / "mixed_kv_native.cu")],
            extra_cflags=["/O2", "/std:c++20"] if os.name == "nt" else ["-O3", "-std=c++20"],
            extra_cuda_cflags=["-O3", "--fmad=false", "-std=c++20"],
            with_cuda=True, verbose=True,
        )
    finally:
        ce.subprocess = original



def _extension(x):
    if not x.is_cuda:
        raise ValueError("Native mixed KV requires CUDA")
    if not load_extension.cache_info().currsize:
        with torch.cuda.device(x.device):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Preload mixed KV kernels before capture")
    return load_extension()


def write(k,v,slots,keys,values,ks,vs,vm):
    if torch.is_grad_enabled() and (k.requires_grad or v.requires_grad):
        raise RuntimeError("Native mixed KV is inference-only")
    return _extension(k).write(k,v,slots,keys,values,ks,vs,vm)


def decode(q,keys,values,ks,vs,vm,slots,valid):
    if torch.is_grad_enabled() and q.requires_grad:
        raise RuntimeError("Native mixed KV is inference-only")
    return _extension(q).decode(q,keys,values,ks,vs,vm,slots,valid)


def gather(keys,values,ks,vs,vm,slots):
    return tuple(_extension(keys).gather(keys,values,ks,vs,vm,slots))


if __name__=="__main__":
    load_extension()
    print("Isocline Infer V2-M4C mixed KV kernels built successfully")
