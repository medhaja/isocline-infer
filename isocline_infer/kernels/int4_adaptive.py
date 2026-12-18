"""Experimental, explicit profile-driven native W4A16 dispatch.

Initialize outside CUDA Graph capture. No model wiring or implicit global state.
Unprofiled shapes use known V1. No online tuning, weight copies or device sync.
"""
import math
import torch
from isocline_infer.kernels import int4_gemv, int4_gemm, int4_gemm_splitk


class Int4Adaptive:
    def __init__(self, profile, device):
        device = torch.device(device)
        if device.type != "cuda":
            raise ValueError("CUDA required")
        if device.index is None:
            device = torch.device("cuda",torch.cuda.current_device())
        with torch.cuda.device(device):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Initialize adaptive dispatch before graph capture")
            properties = torch.cuda.get_device_properties(device)
            profile.validate_device(properties.name,torch.__version__,properties.multi_processor_count)
            int4_gemv.load_extension()
            choices=set(profile.entries.values())
            if "v2" in choices:
                int4_gemm.load_extension()
            if any(c.startswith("v3_s") for c in choices):
                int4_gemm_splitk.load_extension()
        self._profile=profile
        self._device=device

    def backend(self,x,packed_weight,group_size,bias=None):
        if x.device != self._device:
            raise ValueError("Activation device differs from dispatch device")
        if x.ndim < 1 or x.shape[-1] <= 0 or packed_weight.ndim != 2:
            raise ValueError("Invalid activation/weight shape")
        # Exact actual row count (including padded rows for captured graphs).
        k=x.shape[-1]
        m=math.prod(x.shape[:-1])
        n=packed_weight.shape[0]
        # Benchmark measured aligned CUDA allocations; avoid using a tuned
        # GEMM path for storage-offset views with different alignment.
        if (x.storage_offset()*x.element_size()) % 4:
            return "v1"
        return self._profile.select(k,n,m,group_size,bias is not None)

    def __call__(self,x,packed_weight,scales,group_size,bias=None):
        choice=self.backend(x,packed_weight,group_size,bias)
        if choice=="v1":
            return int4_gemv.forward(x,packed_weight,scales,group_size,bias)
        if choice=="v2":
            return int4_gemm.forward(x,packed_weight,scales,group_size,bias)
        return int4_gemm_splitk.forward(x,packed_weight,scales,group_size,bias,
                                        split_k=int(choice[4:]))
