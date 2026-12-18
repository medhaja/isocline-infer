"""Opt-in native W4A16 model integration.

No modification to INT4 quantization format, INT8 behavior, or engine code.
Native modules reuse the existing packed buffers. Initialization happens
outside capture; device/dtype or group changes after activation are unsupported.
"""
import math
import os

import torch
from isocline_infer.models.int4_quantization import Int4Linear, validate_group_size
from isocline_infer.models.int4_model_policy import select_model_backend
from isocline_infer.models.int4_quantization import _PROJECTIONS


class ModelInt4Dispatch:
    def __init__(self, profile, device):
        from isocline_infer.kernels import int4_gemv, int4_gemm, int4_gemm_splitk
        from isocline_infer.kernels.int4_adaptive import Int4Adaptive

        device = torch.device(device)
        if device.type != "cuda":
            raise ValueError("Adaptive INT4 requires CUDA")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available")
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        with torch.cuda.device(device):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Initialize native INT4 before graph capture")
            self.adaptive = Int4Adaptive(profile, device)
            # Fallback paths can need a kernel even if it had no exact-shape
            # wins. Preload serially; never compile during a forward.
            int4_gemv.load_extension()
            int4_gemm.load_extension()
            int4_gemm_splitk.load_extension()
        self.device = device
        self.profile = profile
        self._v1 = int4_gemv.forward
        self._v2 = int4_gemm.forward
        self._v3 = int4_gemm_splitk.forward

    def backend(self, x, packed_weight, group_size, bias=None):
        if x.device != self.device:
            raise ValueError("Activation device differs from INT4 dispatch device")
        if x.ndim < 1 or x.shape[-1] == 0 or packed_weight.ndim != 2:
            raise ValueError("Invalid activation/weight shape")
        k = x.shape[-1]
        n = packed_weight.shape[0]
        m = math.prod(x.shape[:-1])
        aligned = (x.storage_offset() * x.element_size()) % 4 == 0
        return select_model_backend(self.profile,k,n,m,group_size,bias is not None,aligned)

    def __call__(self, x, packed_weight, scales, group_size, bias=None):
        choice = self.backend(x, packed_weight, group_size, bias)
        if choice == "v1":
            return self._v1(x,packed_weight,scales,group_size,bias)
        if choice == "v2":
            return self._v2(x,packed_weight,scales,group_size,bias)
        if choice == "v3_auto":
            return self._v3(x,packed_weight,scales,group_size,bias,split_k=0)
        # Measured explicit Split-K routes, using the validated V4 dispatcher.
        return self.adaptive(x,packed_weight,scales,group_size,bias)


def prepare_int4_backend(device, dtype, group_size, *, backend=None, profile_path=None):
    """Resolve startup flags once, before loading/quantizing the checkpoint."""
    validate_group_size(group_size)
    if backend is None:
        backend = os.environ.get("ISOCLINE_INFER_INT4_BACKEND", "reference")
    if backend == "reference":
        return None
    if backend != "adaptive":
        raise ValueError(f"Unsupported INT4 backend: {backend!r}")
    if torch.device(device).type != "cuda" or dtype != torch.float16:
        raise ValueError("Adaptive INT4 requires CUDA FP16 model weights")
    from isocline_infer.kernels.int4_dispatch_profile import DispatchProfile
    if profile_path is None:
        profile_path = os.environ.get(
            "ISOCLINE_INFER_INT4_DISPATCH_PROFILE", "int4_dispatch_sm86_g64.json")
    profile = DispatchProfile.load(profile_path)
    if profile.group_size != group_size:
        raise ValueError("INT4 group size must match the dispatch profile")
    # ISOCLINE_INFER_INT4_TILED_M2
    overlay_path = os.environ.get("ISOCLINE_INFER_INT4_TILED_PROFILE")
    if overlay_path:
        from isocline_infer.models.int4_tiled_dispatch import TiledModelInt4Dispatch
        return TiledModelInt4Dispatch(profile, device, overlay_path=overlay_path,
                                      base_profile_path=profile_path)
    return ModelInt4Dispatch(profile, device)


def _validate_reference(module, dispatch):
    if type(module) is not Int4Linear:
        raise TypeError("Expected original Int4Linear; do not activate twice")
    if module.packed_weight.device != dispatch.device:
        raise ValueError("Packed weights must already be on the dispatch CUDA device")
    if module.group_size != dispatch.profile.group_size:
        raise ValueError("INT4 group size must match the dispatch profile")
    if module.scales.dtype != torch.float32 or module.scales.device != dispatch.device:
        raise ValueError("INT4 scales must remain FP32 on the dispatch device")
    if module.bias is not None and (module.bias.dtype != torch.float16
                                     or module.bias.device != dispatch.device):
        raise ValueError("Native INT4 bias must be CUDA FP16")
    if not module.packed_weight.is_contiguous() or not module.scales.is_contiguous() or (
            module.bias is not None and not module.bias.is_contiguous()):
        raise ValueError("Existing INT4 packed buffers must be contiguous")


class NativeInt4Linear(Int4Linear):
    """An Int4Linear with the identical packed state_dict, native forward only."""

    def __init__(self, reference, dispatch):
        _validate_reference(reference,dispatch)
        super().__init__(reference.packed_weight, reference.scales,
                         reference.in_features, reference.group_size, reference.bias)
        self._dispatcher = dispatch
        self.eval()

    @classmethod
    def from_linear(cls, linear, group_size=128, *, dispatch):
        return cls(Int4Linear.from_linear(linear,group_size),dispatch)

    def forward(self, x):
        if x.ndim < 1 or x.shape[-1] != self.in_features:
            raise ValueError("Incorrect activation feature dimension")
        if (x.dtype != torch.float16 or x.device != self._dispatcher.device
                or self.packed_weight.device != x.device or self.scales.device != x.device
                or self.scales.dtype != torch.float32):
            raise ValueError("Native INT4 requires CUDA FP16 activations and FP32 scales on the prepared device")
        if self.bias is not None and (self.bias.dtype != torch.float16 or self.bias.device != x.device):
            raise ValueError("Native INT4 bias must be CUDA FP16")
        if x.requires_grad and torch.is_grad_enabled():
            raise RuntimeError("Native INT4 is inference-only")
        # Preserve F.linear's noncontiguous activation semantics; no copy for
        # normal contiguous model activations. Works in graph capture.
        return self._dispatcher(x.contiguous(), self.packed_weight, self.scales,
                                self.group_size, self.bias)

    def extra_repr(self):
        return (f"in_features={self.in_features}, out_features={self.out_features}, "
                f"group_size={self.group_size}, format=int4_native_adaptive")


@torch.no_grad()
def enable_native_model_int4(model, dispatch):
    """Upgrade existing packed reference/calibrated/mixed INT4 projections.
    
    Only the existing INT4 projections are wrapped; untouched FP16/INT8
    projections, embedding, LM head, cache and normalization stay intact.
    All inputs are validated before attaching replacements. No requantization.
    """
    if dispatch is None:
        return 0
    targets = []
    for layer in model.model.layers:
        for path in _PROJECTIONS:
            module = layer.get_submodule(path)
            if isinstance(module, Int4Linear):
                _validate_reference(module, dispatch)
                parent_path, leaf = path.rsplit(".",1)
                targets.append((layer.get_submodule(parent_path),leaf,module))
    if not targets:
        raise ValueError("No reference INT4 projections to activate")
    # Constructors only register existing contiguous buffers. Prepare every
    # replacement before mutation, preserving original model on validation error.
    replacements = [(parent, leaf, NativeInt4Linear(old,dispatch))
                    for parent,leaf,old in targets]
    for parent,leaf,new in replacements:
        setattr(parent,leaf,new)
    return len(replacements)
