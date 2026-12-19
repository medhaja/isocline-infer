"""Load opt-in CUDA graph metadata-update kernel before first capture."""
import os
import sys
from functools import lru_cache
from pathlib import Path

import torch
from torch.utils.cpp_extension import CUDA_HOME,load

_DLL_HANDLES=[]


@lru_cache(maxsize=1)
def load_extension():
    if os.name=="nt":
        for directory in (Path(torch.__file__).parent/"lib",
                          Path(sys.prefix)/"Library"/"bin",
                          Path(CUDA_HOME)/"bin" if CUDA_HOME else None):
            if directory is not None and directory.is_dir():
                _DLL_HANDLES.append(os.add_dll_directory(str(directory)))
    root=Path(__file__).resolve().parent
    return load(name="isocline_infer_fused_graph_metadata_v1",
                sources=[str(root/"fused_graph_metadata.cpp"),str(root/"fused_graph_metadata.cu")],
                extra_cflags=["/O2","/std:c++20"] if os.name=="nt" else ["-O3","-std=c++20"],
                extra_cuda_cflags=["-O3","-std=c++20"],with_cuda=True,verbose=True)
