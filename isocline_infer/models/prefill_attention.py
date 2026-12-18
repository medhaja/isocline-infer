"""Opt-in packed prefill attention. Single-token decode never uses this path."""
import os
from collections import Counter, OrderedDict
import warnings

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from isocline_infer.models.paged_attention import grouped_attention


_COUNTS = Counter()
_UNSUPPORTED = Counter()
_CACHE = OrderedDict()
_CACHE_LIMIT = 128
_TILE = 128


def prefill_stats():
    return dict(paths=dict(_COUNTS), unsupported=dict(_UNSUPPORTED), cached_shapes=len(_CACHE))


def reset_prefill_stats(*, clear_choices=False):
    _COUNTS.clear()
    _UNSUPPORTED.clear()
    if clear_choices:
        _CACHE.clear()


def _validate(q, k, v):
    if q.ndim != 4 or k.ndim != 4 or k.shape != v.shape:
        raise ValueError("Expected [B,H,T,D] Q/K/V")
    if q.shape[0] != k.shape[0] or q.shape[-1] != k.shape[-1]:
        raise ValueError("Q/K batch or head dimension mismatch")
    if not k.shape[1] or q.shape[1] % k.shape[1]:
        raise ValueError("Invalid GQA head counts")
    if not 0 < q.shape[-2] <= k.shape[-2]:
        raise ValueError("K/V must include the entire query suffix")
    if q.device != k.device or k.device != v.device or q.dtype != k.dtype or k.dtype != v.dtype:
        raise ValueError("Q/K/V dtype and device must match")


def tiled_prefill_attention(q, k, v, *, tile_size=_TILE):
    """Memory-bounded reference: query blocks, each with its causal KV prefix.

    This bounds score memory by O(B*Hq*tile_size*Tk), not full FlashAttention.
    GQA remains compact. Within a tile, the existing reference uses a
    lower-right causal mask, including historical KV.
    """
    _validate(q, k, v)
    if tile_size < 1:
        raise ValueError("tile_size must be positive")
    q_len, k_len = q.shape[-2], k.shape[-2]
    past = k_len - q_len
    if q_len <= tile_size:
        return grouped_attention(q, k, v, causal=True)
    out = torch.empty_like(q)
    for start in range(0, q_len, tile_size):
        end = min(start + tile_size, q_len)
        prefix = past + end
        out[..., start:end, :] = grouped_attention(
            q[..., start:end, :], k[..., :prefix, :], v[..., :prefix, :], causal=True)
    return out


def _unsupported(exc):
    # Do not swallow programming errors, OOM or invalid CUDA execution.
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return False
    msg = str(exc).lower()
    return any(s in msg for s in (
        "no available kernel", "no viable backend", "no suitable kernel",
        "no execution plans support", "cudnn_status_not_supported",
        "no execution plan", "no kernel found to launch",
    ))


def _candidates(q, k):
    # Ordinary SDPA is_causal is upper-left for rectangular shapes. Flash
    # is tried only for square inputs; rectangular inputs explicitly use a
    # lower-right additive mask on efficient/cuDNN paths.
    names = (["FLASH_ATTENTION", "EFFICIENT_ATTENTION", "CUDNN_ATTENTION"]
             if q.shape[-2] == k.shape[-2]
             else ["EFFICIENT_ATTENTION", "CUDNN_ATTENTION"])
    return [n for n in names if hasattr(SDPBackend, n)]


def _fused(q, k, v, name):
    q_len, k_len = q.shape[-2], k.shape[-2]
    square = q_len == k_len
    gqa = q.shape[1] != k.shape[1]
    # Flash accepts compact GQA. Efficient/cuDNN get explicit KV replication
    # for compatibility; it is only temporary and does not alter cache format.
    if gqa and name != "FLASH_ATTENTION":
        repeats = q.shape[1] // k.shape[1]
        k = k.repeat_interleave(repeats, dim=1)
        v = v.repeat_interleave(repeats, dim=1)
        gqa = False
    mask = None
    if not square:
        # Pad backing storage to preserve aligned row strides for efficient
        # attention even when the true KV length is irregular.
        width = (k_len + 15) // 16 * 16
        keys = torch.arange(width, device=q.device)
        queries = torch.arange(k_len-q_len, k_len, device=q.device)
        mask = torch.zeros((q_len, width), device=q.device, dtype=q.dtype)
        mask.masked_fill_(keys[None, :] > queries[:, None], float("-inf"))
        mask = mask[:, :k_len][None, None]
    with sdpa_kernel(getattr(SDPBackend, name)):
        return F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, dropout_p=0.0,
            is_causal=square, enable_gqa=gqa)


def _remember(key, value):
    _CACHE[key] = value
    _CACHE.move_to_end(key)
    if len(_CACHE) > _CACHE_LIMIT:
        _CACHE.popitem(last=False)


def prefill_attention(q, k, v, *, mode=None):
    """Opt-in dispatch for packed multi-token prefill.

    auto: forced fused SDPA (no math backend), else query-tiled reference.
    tiled: reference query tiling, portable on CUDA and CPU.
    reference: original grouped attention. Default and all one-token paths.
    """
    if q.shape[-2] == 1:
        return grouped_attention(q, k, v, causal=True)
    mode = os.environ.get("ISOCLINE_INFER_PREFILL_ATTENTION", "reference") if mode is None else mode
    if mode == "reference":
        return grouped_attention(q, k, v, causal=True)
    if mode not in ("auto", "tiled"):
        raise ValueError("ISOCLINE_INFER_PREFILL_ATTENTION must be reference, auto, or tiled")
    _validate(q, k, v)
    if mode == "auto" and q.is_cuda and q.dtype in (torch.float16, torch.bfloat16) and q.shape[-2] >= 32:
        # Consistent SDPA layout and bounded shape cache. A backend is only
        # credited if it actually executes with that backend alone enabled.
        q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
        key = (str(q.device), q.dtype, tuple(q.shape), tuple(k.shape))
        known = key in _CACHE
        selected = _CACHE.get(key)
        if known:
            _CACHE.move_to_end(key)
        names = ([selected] if selected is not None else []) if known else _candidates(q, k)
        for name in names:
            try:
                # Unsupported-kernel probes often emit several warnings.
                # Record their failure in stats rather than repeating them
                # hundreds of times over layers.
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", category=UserWarning, module=r"torch.*")
                    result = _fused(q, k, v, name)
            except RuntimeError as exc:
                if not _unsupported(exc):
                    raise
                _UNSUPPORTED[name] += 1
                continue
            _remember(key, name)
            _COUNTS[name.lower()] += 1
            return result
        _remember(key, None)
    _COUNTS["tiled_reference"] += 1
    return tiled_prefill_attention(q, k, v)
