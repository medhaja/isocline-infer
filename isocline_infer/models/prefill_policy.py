"""M6B opt-in chunked SDPA dispatch; compressed cache numerical guard."""
from collections import Counter, OrderedDict
import os

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
try:
    from torch.nn.attention.bias import causal_lower_right
except ImportError:
    causal_lower_right = None

from isocline_infer.memory.paged_cache import PagedKVCache
from isocline_infer.models.attention_precision import fp32_attention_enabled
from isocline_infer.models.paged_attention import grouped_attention
from isocline_infer.models.prefill_attention import (
    prefill_attention, prefill_stats, reset_prefill_stats, _unsupported, _validate,
    tiled_prefill_attention,
)

_PATHS = Counter()
_FAILURES = Counter()
_DISABLED = OrderedDict()
_MAX_DISABLED = 128


def reset_policy_stats(*, clear_choices=False):
    reset_prefill_stats(clear_choices=clear_choices)
    _PATHS.clear()
    _FAILURES.clear()
    if clear_choices:
        _DISABLED.clear()


def policy_stats():
    return dict(paths=dict(_PATHS), failures=dict(_FAILURES),
                disabled_shapes=len(_DISABLED), m6a=prefill_stats())


def _disable(key, reason):
    _DISABLED[key] = reason
    _DISABLED.move_to_end(key)
    if len(_DISABLED) > _MAX_DISABLED:
        _DISABLED.popitem(last=False)
    _FAILURES[reason] += 1


def suffix_attention(q, k, v):
    """Compact-GQA lower-right causal SDPA, with honest backend telemetry.

    Public CausalBias API can dispatch to an optimized kernel. Only Flash is
    enabled in the scope; the benchmark independently records actual ATen
    operators rather than inferring kernel identity from this function name.
    """
    _validate(q,k,v)
    q_len, k_len = q.shape[-2], k.shape[-2]
    if q_len == 1 or q_len < 32:
        _PATHS["small_reference"] += 1
        return grouped_attention(q,k,v,causal=True)
    if q_len == k_len:
        _PATHS["square_m6a"] += 1
        return prefill_attention(q,k,v,mode="auto")
    if (causal_lower_right is not None and q.is_cuda and
        q.dtype in (torch.float16,torch.bfloat16)):
        q,k,v = q.contiguous(), k.contiguous(), v.contiguous()
        key=(str(q.device),q.dtype,tuple(q.shape),tuple(k.shape))
        if key not in _DISABLED:
            try:
                with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                    result=F.scaled_dot_product_attention(
                        q,k,v,attn_mask=causal_lower_right(q_len,k_len),
                        dropout_p=0.0,is_causal=False,
                        enable_gqa=q.shape[1]!=k.shape[1])
            except TypeError as e:
                # Compatibility with older CausalBias variants only.
                if "enable_gqa" not in str(e):raise
                _disable(key,"causal_bias_gqa_unsupported")
            except NotImplementedError:
                _disable(key,"causal_bias_not_implemented")
            except RuntimeError as e:
                if not _unsupported(e):raise
                _disable(key,"no_flash_suffix_kernel")
            else:
                _PATHS["lower_right_sdpa"] += 1
                return result
        else:
            _DISABLED.move_to_end(key)
    # Short chunks were slower with M6A explicit-mask efficient SDPA.
    # Retain reference for them; tile larger query chunks for bounded memory.
    _PATHS["suffix_reference_fallback"] += 1
    return tiled_prefill_attention(q,k,v)


def packed_prefill_attention(q,k,v,cache,*,mode=None):
    """Route on the actual cache class, not mutable environment metadata.

    reference/auto/tiled: unchanged M6A modes.
    guarded: only the exact dense FP16 PagedKVCache uses M6B.
    suffix: unguarded experimental M6B diagnostics.
    """
    if fp32_attention_enabled() or q.shape[-2]==1:
        return grouped_attention(q,k,v,causal=True)
    mode=os.environ.get("ISOCLINE_INFER_PREFILL_ATTENTION","reference") if mode is None else mode
    if mode=="guarded":
        # All known compressed implementations subclass PagedKVCache or
        # implement its interface. Exact class identity is deliberate:
        # no approximation in ANY chunk, including the first chunk, because
        # perturbations can compound when subsequent KV writes are quantized.
        if type(cache) is not PagedKVCache or cache.dtype != torch.float16:
            _PATHS["guarded_cache_reference"] += 1
            return grouped_attention(q,k,v,causal=True)
        return suffix_attention(q,k,v)
    if mode=="suffix":
        return suffix_attention(q,k,v)
    return prefill_attention(q,k,v,mode=mode)
