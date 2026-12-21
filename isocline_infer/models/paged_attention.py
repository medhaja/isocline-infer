
import math

import torch
from isocline_infer.models.attention_precision import (
    fp32_attention_enabled, stable_grouped_attention, stable_vectorized_gqa
)


def grouped_attention(
    q,
    k,
    v,
    causal=True
):
    """
    q: [B, H_q, T_q, D]
    k: [B, H_kv, T_k, D]
    v: [B, H_kv, T_k, D]

    Returns [B, H_q, T_q, D].
    """

    if fp32_attention_enabled():
        return stable_grouped_attention(q, k, v, causal=causal)
    batch, query_heads, q_len, dim = q.shape

    kv_heads = k.shape[1]

    k_len = k.shape[-2]

    if query_heads % kv_heads:

        raise ValueError(
            "Invalid GQA configuration"
        )

    groups = query_heads // kv_heads

    # [B, H_kv, G, T_q, D]
    grouped_q = q.reshape(
        batch,
        kv_heads,
        groups,
        q_len,
        dim
    )

    # Calculate attention without explicitly
    # calling repeat_kv.
    scores = torch.einsum(
        "bhgtd,bhsd->bhgts",
        grouped_q,
        k
    ) / math.sqrt(dim)

    if causal and q_len > 1:

        query_positions = torch.arange(
            k_len - q_len,
            k_len,
            device=q.device
        ).unsqueeze(-1)

        key_positions = torch.arange(
            k_len,
            device=q.device
        ).unsqueeze(0)

        mask = key_positions > query_positions

        scores = scores.masked_fill(
            mask,
            float("-inf")
        )

    probabilities = torch.softmax(
        scores.float(),
        dim=-1
    ).to(q.dtype)

    output = torch.einsum(
        "bhgts,bhsd->bhgtd",
        probabilities,
        v
    )

    return output.reshape(
        batch,
        query_heads,
        q_len,
        dim
    )


def paged_attention_reference(
    q,
    cache,
    layer_idx,
    read_slots
):

    key, value = cache.gather(
        layer_idx,
        read_slots
    )

    return grouped_attention(
        q,
        key,
        value,
        causal=True
    )


def prepare_decode_batch(batch, *, chunked=False, chunk_alignment=1):
    """Build shared padded slot indices once per pure-decode forward.

    Mixed/prefill batches retain the reference path. With chunked=True,
    oversized or ragged pure-decode batches use bounded groups.
    """
    segments = batch.segments
    if len(segments) < 2 or len(segments) != batch.num_tokens:
        return None
    if any(s.query_length != 1 or s.past_length <= 0
           or s.start != i for i, s in enumerate(segments)):
        return None
    slots = [s.read_slots for s in segments]
    lengths = [s.numel() for s in slots]
    if any(n != s.past_length + 1 for n, s in zip(lengths, segments)):
        return None
    width = max(lengths)
    # Avoid excessive padding or large temporary gathers.
    if len(slots) * width > 2 * sum(lengths) or len(slots) * width > 65536:
        if not chunked:
            return None
        from isocline_infer.models.chunked_decode import DecodeChunks, ranges, record, aligned_width
        groups = ranges(lengths,alignment=chunk_alignment)
        if groups is None:
            return None
        entries = tuple((a, b, *_pad_decode_slots(slots[a:b], lengths[a:b],
                         width=aligned_width(max(lengths[a:b]),chunk_alignment)))
                        for a, b in groups)
        record(entries, len(slots))
        return DecodeChunks(entries)
    dense = getattr(batch,"dense_decode_slots",None)
    if dense is not None:
        # The compact builder owns the slot matrix and the corresponding
        # segment views. It only supplies uniform, ordered decode rows.
        if (tuple(dense.shape)!=(len(slots),width) or dense.dtype!=torch.long
                or not dense.is_contiguous() or any(n!=width for n in lengths)
                or dense.device!=slots[0].device):
            raise ValueError("Invalid compact decode metadata")
        return dense.reshape(-1),torch.ones_like(dense,dtype=torch.bool)
    return _pad_decode_slots(slots, lengths)


def _pad_decode_slots(slots, lengths, *, width=None):
    actual=max(lengths)
    width=actual if width is None else width
    if width<actual:
        raise ValueError("Padding width shorter than a real history")
    padded = torch.nn.utils.rnn.pad_sequence(slots, batch_first=True)
    if width>actual:
        padded=torch.cat((padded,padded[:,:1].expand(-1,width-actual)),dim=1)
    length_tensor = torch.tensor(lengths, device=padded.device)
    valid = torch.arange(width, device=padded.device)[None, :] < length_tensor[:, None]
    # Duplicate a valid slot for padding; never read uninitialized cache slots.
    padded = torch.where(valid, padded, padded[:, :1])
    return padded.reshape(-1), valid


def vectorized_decode_attention(q, cache, layer_idx, metadata):
    """One GQA calculation across independent single-token requests."""
    slots, valid = metadata
    requests, width = valid.shape
    key, value = cache.gather(layer_idx, slots)
    kv_heads, dim = key.shape[1], key.shape[-1]
    query_heads = q.shape[1]
    groups = query_heads // kv_heads
    # Gather returns [1, H_kv, requests * width, D].
    key = key.reshape(kv_heads, requests, width, dim).permute(1, 0, 2, 3)
    value = value.reshape(kv_heads, requests, width, dim).permute(1, 0, 2, 3)
    queries = q.permute(2, 1, 0, 3).reshape(requests, kv_heads, groups, 1, dim)
    if fp32_attention_enabled():
        output = stable_vectorized_gqa(queries, key, value, valid, q.dtype)
        return output.reshape(requests, query_heads, 1, dim).permute(2, 1, 0, 3)
    scores = torch.einsum("bhgtd,bhsd->bhgts", queries, key) / math.sqrt(dim)
    scores = scores.masked_fill(~valid[:, None, None, None, :], float("-inf"))
    probabilities = torch.softmax(scores.float(), dim=-1).to(q.dtype)
    output = torch.einsum("bhgts,bhsd->bhgtd", probabilities, value)
    return output.reshape(requests, query_heads, 1, dim).permute(2, 1, 0, 3)
