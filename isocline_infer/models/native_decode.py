"""Feature-flagged native single-token paged attention dispatch.

The scheduler owns slot validity and KV lifetime. No metadata tensor is
read on the host, and all decisions depend only on static tensor properties.
"""
import os
import torch

from isocline_infer.models.paged_attention import vectorized_decode_attention
from isocline_infer.models.chunked_decode import DecodeChunks
from isocline_infer.models.attention_precision import fp32_attention_enabled

NATIVE_PAGED_ATTENTION_ENABLED = os.environ.get("ISOCLINE_INFER_NATIVE_PAGED_ATTENTION", "0") == "1"
_V1 = None
_V2 = None
_D128 = None
_D128_DISPATCH_CALLS = 0


def initialize_native_paged_attention():
    global _V1, _V2
    if _V1 is None:
        from isocline_infer.kernels.native_paged_attention import load_extension
        _V1 = load_extension()
    if _V2 is None:
        from isocline_infer.kernels.native_paged_attention_v2 import load_extension
        _V2 = load_extension()
    return _V1, _V2


def initialize_native_paged_attention_d128():
    global _D128
    if _D128 is None:
        from isocline_infer.kernels.native_paged_attention_d128 import load_extension
        _D128 = load_extension()
    return _D128


def d128_dispatch_calls():
    """Host dispatches, including graph capture; not GPU replay counts."""
    return _D128_DISPATCH_CALLS


def _native_d128(q, cache, layer_idx, metadata):
    global _D128_DISPATCH_CALLS
    # This path implements the FP32 attention policy. Disable it by default;
    # do not alter legacy FP16 or compressed KV semantics.
    if os.environ.get("ISOCLINE_INFER_NATIVE_PAGED_ATTENTION_D128", "0") != "1":
        return None
    if torch.is_grad_enabled() or getattr(cache, "kv_format", "fp16") != "fp16":
        return None
    slots, valid = metadata
    if (not q.is_cuda or q.dtype != torch.float16 or q.ndim != 4
            or q.shape[0] != 1 or q.shape[-1] != 128
            or not 1 <= q.shape[1] <= 128 or not 1 <= q.shape[2] <= 32
            or valid.ndim != 2 or not 1 <= valid.shape[1] <= 2048
            or slots.ndim != 1 or valid.shape[0] != q.shape[2]
            or slots.numel() != valid.numel()
            or valid.dtype != torch.bool or slots.dtype != torch.long
            or not valid.is_contiguous() or not slots.is_contiguous()
            or slots.device != q.device or valid.device != q.device):
        return None
    keys, values = getattr(cache, "keys", None), getattr(cache, "values", None)
    if (not isinstance(keys, torch.Tensor) or not isinstance(values, torch.Tensor)
            or keys.ndim != 5 or keys.shape != values.shape
            or keys.shape[-1] != 128 or keys.shape[-2] <= 0
            or q.shape[1] % keys.shape[-2] or keys.shape[1] <= 0 or keys.shape[2] <= 0
            or not 0 <= layer_idx < keys.shape[0]
            or keys.dtype != torch.float16 or values.dtype != torch.float16
            or keys.device != q.device or values.device != q.device
            or not keys.is_contiguous() or not values.is_contiguous()):
        return None
    if _D128 is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Preload D128 paged attention before CUDA Graph capture")
        initialize_native_paged_attention_d128()
    _D128_DISPATCH_CALLS += 1
    return _D128.forward(q, keys[layer_idx], values[layer_idx], slots, valid)


def select_backend(rows, width):
    # Conservative initial policy for the tested Qwen/RTX 3060 regime.
    if not (1 <= rows <= 32 and 1 <= width <= 2048):
        return "torch"
    return "v1" if width <= 64 else "v2"


def decode_attention(q, cache, layer_idx, metadata):
    from isocline_infer.models.block_table_decode import BlockTableDecode
    if isinstance(metadata, BlockTableDecode):
        from isocline_infer.memory.paged_cache import PagedKVCache
        if (type(cache) is not PagedKVCache or cache.dtype != torch.float16
                or fp32_attention_enabled() or torch.is_grad_enabled()):
            raise ValueError("Direct block-table GQA requires legacy FP16 paged inference")
        from isocline_infer.kernels.block_table_gqa import block_table_gqa
        return block_table_gqa(q,cache.keys[layer_idx],cache.values[layer_idx],
                               metadata.table,metadata.lengths,warps=8)
    if isinstance(metadata, DecodeChunks):
        # Use the proven vectorized reference per bounded chunk. In
        # particular, do not introduce an experimental native kernel into
        # this ablation. Concatenate in the original packed query order.
        return torch.cat([
            vectorized_decode_attention(q[:, :, a:b, :], cache, layer_idx, (slots, valid))
            for a, b, slots, valid in metadata.entries
        ], dim=2)

    def fallback():
        return vectorized_decode_attention(q, cache, layer_idx, metadata)

    # M8A: the new D128 kernel explicitly implements the FP32 accumulation
    # policy. V1/V2 and compressed native kernels remain bypassed in this mode.
    if fp32_attention_enabled():
        result = _native_d128(q, cache, layer_idx, metadata)
        return fallback() if result is None else result

    # ISOCLINE_INFER_INT8_KV_M3B: dtype-specific dispatch, independent of FP16 flag.
    if getattr(cache, "kv_format", None) in ("int8", "packed_kv"):
        if torch.is_grad_enabled():
            return fallback()
        return cache.native_decode(q, layer_idx, metadata)
    if os.environ.get("ISOCLINE_INFER_EXPERIMENTAL_DECODE", "off") != "off":
        from isocline_infer.models.experimental_decode import try_decode
        experimental = try_decode(q, cache, layer_idx, metadata)
        if experimental is not None:
            return experimental
    if not NATIVE_PAGED_ATTENTION_ENABLED or torch.is_grad_enabled():
        return fallback()
    slots, valid = metadata
    if (not q.is_cuda or q.dtype != torch.float16 or q.ndim != 4
            or q.shape[0] != 1 or q.shape[1] != 14 or q.shape[-1] != 64
            or valid.ndim != 2 or slots.ndim != 1
            or valid.shape[0] != q.shape[2] or slots.numel() != valid.numel()
            or valid.dtype != torch.bool or slots.dtype != torch.long
            or not valid.is_contiguous() or not slots.is_contiguous()
            or valid.device != q.device or slots.device != q.device):
        return fallback()
    backend = select_backend(*valid.shape)
    if backend == "torch":
        return fallback()

    keys = getattr(cache, "keys", None)
    values = getattr(cache, "values", None)
    if (not isinstance(keys, torch.Tensor) or not isinstance(values, torch.Tensor)
            or keys.ndim != 5 or values.shape != keys.shape
            or keys.shape[-2:] != (2, 64)
            or keys.shape[1] <= 0 or keys.shape[2] <= 0
            or not 0 <= layer_idx < keys.shape[0]
            or keys.dtype != torch.float16 or values.dtype != torch.float16
            or keys.device != q.device or values.device != q.device
            or not keys.is_contiguous() or not values.is_contiguous()):
        return fallback()

    if _V1 is None or _V2 is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Preload native paged attention before CUDA Graph capture")
        initialize_native_paged_attention()
    kernel = _V1 if backend == "v1" else _V2
    return kernel.forward(q, keys[layer_idx], values[layer_idx], slots, valid)
