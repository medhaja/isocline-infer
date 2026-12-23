
import math
import os

import torch
from torch import nn
import torch.nn.functional as F

from isocline_infer.models.rope import (
    RotaryEmbedding,
    apply_rotary_embedding
)
from isocline_infer.memory.dynamic_cache import LayerKVCache
from isocline_infer.models.native_decode import decode_attention
from isocline_infer.models.attention_precision import (
    fp32_attention_enabled, stable_grouped_attention, stable_static_attention
)
from isocline_infer.models.paged_attention import (
    grouped_attention,
    paged_attention_reference,
    vectorized_decode_attention
)

def repeat_kv(x, num_groups):
    """
    Expand KV heads to match query heads.

    Input:  [B, H_kv, T, D]
    Output: [B, H_q, T, D]
    """

    if num_groups == 1:
        return x

    return x.repeat_interleave(
        num_groups, dim=1
    )


def scaled_dot_product_attention(
    q,
    k,
    v,
    causal=True
):
    """
    Educational reference implementation.

    q: [B, H, T_q, D]
    k: [B, H, T_k, D]
    v: [B, H, T_k, D]
    """

    if fp32_attention_enabled():
        return stable_grouped_attention(q, k, v, causal=causal)
    head_dim = q.shape[-1]

    scores = torch.matmul(
        q,
        k.transpose(-2, -1)
    ) / math.sqrt(head_dim)

    if causal and q.shape[-2] > 1:

        q_len = q.shape[-2]
        k_len = k.shape[-2]

        assert k_len >= q_len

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

    output = torch.matmul(
        probabilities, v
    )

    return output


class Attention(nn.Module):

    def __init__(
        self,
        hidden_size=896,
        num_heads=14,
        num_kv_heads=2,
        rope_base=1000000.0
    ):
        super().__init__()

        assert hidden_size % num_heads == 0
        assert num_heads % num_kv_heads == 0

        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads

        self.head_dim = hidden_size // num_heads

        self.num_groups = (
            num_heads // num_kv_heads
        )

        # Qwen uses biases for Q, K and V.
        self.q_proj = nn.Linear(
            hidden_size,
            num_heads * self.head_dim,
            bias=True
        )

        self.k_proj = nn.Linear(
            hidden_size,
            num_kv_heads * self.head_dim,
            bias=True
        )

        self.v_proj = nn.Linear(
            hidden_size,
            num_kv_heads * self.head_dim,
            bias=True
        )

        self.o_proj = nn.Linear(
            num_heads * self.head_dim,
            hidden_size,
            bias=False
        )

        # Experimental FP16 inference-only packed storage. The original
        # named Linear parameters remain views into this allocation.
        self.register_buffer("_packed_qkv_weight", None, persistent=False)
        self.register_buffer("_packed_qkv_bias", None, persistent=False)

        self.rope = RotaryEmbedding(
            self.head_dim,
            base=rope_base
        )

    
    # SM86 Qwen2.5-0.5B roofline showed wins at these exact row counts.
    # Other rows deliberately retain the original GEMMs, including M=128/1024.
    PACKED_QKV_ROWS = frozenset((1, 8, 32, 512, 4096))

    def pack_qkv(self):
        """Pack once before graph capture; preserve checkpoint names/storage.

        Replacing Parameters is intentional: this path is for a frozen
        inference model, not a live training model or optimizer.
        """
        modules = (self.q_proj, self.k_proj, self.v_proj)
        if self.training or any(type(m) is not nn.Linear or m.bias is None
                                for m in modules):
            raise ValueError("Packed QKV requires frozen ordinary Linear modules")
        params = [p for m in modules for p in (m.weight, m.bias)]
        if any(p.requires_grad or p.is_meta or p.dtype != torch.float16
               or p.device != params[0].device for p in params):
            raise ValueError("Packed QKV requires materialized frozen FP16 weights")
        widths = tuple(m.out_features for m in modules)
        if self.hidden_size != 896 or widths != (896, 128, 128):
            raise ValueError("Packed QKV profile is qualified only for Qwen2.5-0.5B geometry")
        with torch.inference_mode(False), torch.no_grad():
            w = torch.cat([m.weight for m in modules], dim=0)
            b = torch.cat([m.bias for m in modules], dim=0)
            for m, weight, bias in zip(modules, w.split(widths), b.split(widths)):
                m.weight = nn.Parameter(weight, requires_grad=False)
                m.bias = nn.Parameter(bias, requires_grad=False)
            self._packed_qkv_weight = w
            self._packed_qkv_bias = b

    def _packed_qkv_aliases_valid(self):
        # A device/dtype conversion or load_state_dict(assign=True) can
        # replace parameters. Never use a stale packed copy in that case.
        w, b = self._packed_qkv_weight, self._packed_qkv_bias
        if w is None or b is None:
            return False
        offset = 0
        for m in (self.q_proj, self.k_proj, self.v_proj):
            if type(m) is not nn.Linear or m.bias is None:
                return False
            for original, packed, start in (
                    (m.weight, w, offset*self.hidden_size),
                    (m.bias, b, offset)):
                if (original.device != packed.device or original.dtype != packed.dtype
                        or not original.is_contiguous() or original.requires_grad
                        or original.data_ptr() != packed.data_ptr()+start*packed.element_size()):
                    return False
            offset += m.out_features
        return True

    def _use_packed_qkv(self, x):
        w = self._packed_qkv_weight
        return (w is not None and not self.training and not torch.is_grad_enabled()
                and x.is_cuda and x.dtype == torch.float16 and x.device == w.device
                and x.shape[-1] == self.hidden_size
                and x.numel()//self.hidden_size in self.PACKED_QKV_ROWS
                and self._packed_qkv_aliases_valid())

    def _project_qkv(self, x):
        if self._use_packed_qkv(x):
            packed = F.linear(x, self._packed_qkv_weight, self._packed_qkv_bias)
            # Downstream code reshapes head dimensions and may materialize
            # views as needed. No split copy here.
            return packed.split((896, 128, 128), dim=-1)
        return self.q_proj(x), self.k_proj(x), self.v_proj(x)

    def forward(
        self,
        x,
        position_ids=None,
        past_key_value=None,
        use_cache=False
    ):

        batch, seq_len, _ = x.shape

        past_len = (
            past_key_value.seq_len
            if past_key_value is not None
            else 0
        )

        # Positions must continue from the cache.
        if position_ids is None:

            position_ids = torch.arange(
                past_len,
                past_len + seq_len,
                device=x.device
            ).expand(batch, -1)

        # Compute Q, K and V for NEW tokens only.
        q, k, v = self._project_qkv(x)

        q = q.reshape(
            batch,
            seq_len,
            self.num_heads,
            self.head_dim
        ).transpose(1, 2)

        k = k.reshape(
            batch,
            seq_len,
            self.num_kv_heads,
            self.head_dim
        ).transpose(1, 2)

        v = v.reshape(
            batch,
            seq_len,
            self.num_kv_heads,
            self.head_dim
        ).transpose(1, 2)

        # Apply RoPE only to newly computed Q/K.
        cos, sin = self.rope(q, position_ids)

        q, k = apply_rotary_embedding(
            q, k, cos, sin
        )

        # Combine historical KV with new KV.
        if past_key_value is not None:

            present = past_key_value.append(
                k, v
            )

        else:

            present = LayerKVCache(
                key=k.contiguous(),
                value=v.contiguous()
            )

        # Expand KV heads only for attention.
        # Keep the stored cache compact.
        expanded_k = repeat_kv(
            present.key,
            self.num_groups
        )

        expanded_v = repeat_kv(
            present.value,
            self.num_groups
        )

        output = scaled_dot_product_attention(
            q,
            expanded_k,
            expanded_v,
            causal=True
        )

        output = output.transpose(
            1, 2
        ).contiguous()

        output = output.reshape(
            batch,
            seq_len,
            self.hidden_size
        )

        output = self.o_proj(output)

        if use_cache:
            return output, present

        return output
    
    def forward_static(
        self,
        x,
        cache,
        layer_idx,
        positions,
        is_prefill=False
    ):

        batch, seq_len, _ = x.shape

        position_ids = positions.unsqueeze(
            0
        ).expand(batch, -1)

        # Compute projections for new tokens.
        q, k, v = self._project_qkv(x)

        q = q.reshape(
            batch,
            seq_len,
            self.num_heads,
            self.head_dim
        ).transpose(1, 2)

        k = k.reshape(
            batch,
            seq_len,
            self.num_kv_heads,
            self.head_dim
        ).transpose(1, 2)

        v = v.reshape(
            batch,
            seq_len,
            self.num_kv_heads,
            self.head_dim
        ).transpose(1, 2)

        # Apply positional encoding.
        cos, sin = self.rope(
            q,
            position_ids
        )

        q, k = apply_rotary_embedding(
            q, k, cos, sin
        )

        # Update preallocated cache storage.
        cache.write(
            layer_idx,
            k,
            v,
            positions
        )

        if is_prefill:

            # Initial prompt starts at position 0.
            # Do not attend over unused capacity.
            k_attn = repeat_kv(
                k,
                self.num_groups
            )

            v_attn = repeat_kv(
                v,
                self.num_groups
            )

            output = scaled_dot_product_attention(
                q,
                k_attn,
                v_attn,
                causal=True
            )

        else:

            # Decode always sees fixed-size buffers.
            cached_k, cached_v = cache.get_layer(
                layer_idx
            )

            k_attn = repeat_kv(
                cached_k,
                self.num_groups
            )

            v_attn = repeat_kv(
                cached_v,
                self.num_groups
            )

            output = (
                static_scaled_dot_product_attention(
                    q,
                    k_attn,
                    v_attn,
                    query_positions=positions,
                    key_positions=cache.positions
                )
            )

        output = output.transpose(
            1, 2
        ).contiguous()

        output = output.reshape(
            batch,
            seq_len,
            self.hidden_size
        )

        return self.o_proj(output)
    
    def forward_paged(
        self,
        x,
        cache,
        layer_idx,
        positions,
        write_slots,
        read_slots,
        is_prefill=False
    ):

        batch, seq_len, _ = x.shape

        position_ids = positions.unsqueeze(
            0
        ).expand(batch, -1)

        q, k, v = self._project_qkv(x)

        q = q.reshape(
            batch,
            seq_len,
            self.num_heads,
            self.head_dim
        ).transpose(1, 2)

        k = k.reshape(
            batch,
            seq_len,
            self.num_kv_heads,
            self.head_dim
        ).transpose(1, 2)

        v = v.reshape(
            batch,
            seq_len,
            self.num_kv_heads,
            self.head_dim
        ).transpose(1, 2)

        cos, sin = self.rope(
            q,
            position_ids
        )

        q, k = apply_rotary_embedding(
            q, k, cos, sin
        )

        # Store newly computed K/V.
        cache.write(
            layer_idx,
            write_slots,
            k,
            v
        )

        if is_prefill:

            # Initial full prompt: no gather
            # is necessary.
            output = grouped_attention(
                q,
                k,
                v,
                causal=True
            )

        else:

            # Historical KV may be spread
            # across non-adjacent blocks.
            output = paged_attention_reference(
                q,
                cache,
                layer_idx,
                read_slots
            )

        output = output.transpose(
            1, 2
        ).contiguous()

        output = output.reshape(
            batch,
            seq_len,
            self.hidden_size
        )

        return self.o_proj(output)
    def forward_batch(
        self,
        x,
        cache,
        layer_idx,
        batch,
        decode_metadata=None
    ):

        from isocline_infer.models.paged_attention import (
            grouped_attention
        )

        _, num_tokens, _ = x.shape

        # One projection operation per packed batch.
        q, k, v = self._project_qkv(x)

        q = q.reshape(
            1,
            num_tokens,
            self.num_heads,
            self.head_dim
        ).transpose(1, 2)

        k = k.reshape(
            1,
            num_tokens,
            self.num_kv_heads,
            self.head_dim
        ).transpose(1, 2)

        v = v.reshape(
            1,
            num_tokens,
            self.num_kv_heads,
            self.head_dim
        ).transpose(1, 2)

        # Every token retains its request-specific absolute position.
        # Native prefill suffixes consume K/V directly from the pool; any
        # reference decode prefix also gathers from it. Therefore fused
        # rotation can avoid materializing K altogether.
        shared=getattr(batch,"prefill_rope",None)
        if shared is None:
            cos,sin=self.rope(q,batch.positions.unsqueeze(0))
        else:
            from isocline_infer.models.prefill_rope import decode_mode_for
            direct_rope=decode_mode_for(batch,decode_metadata)!="off"
            if direct_rope:
                from isocline_infer.memory.paged_cache import PagedKVCache
                from isocline_infer.models.attention_precision import fp32_attention_enabled
                if type(cache) is not PagedKVCache or cache.dtype!=torch.float16 or fp32_attention_enabled():
                    raise ValueError("Decode RoPE requires trusted legacy FP16 paged KV")
            elif getattr(batch,"mixed_prefill_metadata",None) is None or decode_metadata is not None:
                raise ValueError("Shared RoPE requires native prefill or trusted direct decode")
            _,cos,sin=shared

        if shared is not None and shared[0]=="fused":
            from isocline_infer.kernels.prefill_rope_write import rope_write
            q=rope_write(q,k,v,cos,sin,batch.write_slots,
                         cache.keys[layer_idx],cache.values[layer_idx])
            if direct_rope:
                self._decode_fused_rope_calls=getattr(self,"_decode_fused_rope_calls",0)+1
            else:
                self._prefill_fused_rope_calls=getattr(self,"_prefill_fused_rope_calls",0)+1
        else:
            q,k=apply_rotary_embedding(q,k,cos,sin)
            cache.write(layer_idx,batch.write_slots,k,v)

        if decode_metadata is not None:
            output = decode_attention(
                q, cache, layer_idx, decode_metadata
            )
        else:
            outputs = []
            mixed=getattr(batch,"mixed_block_decode_metadata",None)
            prefix_rows=0
            if mixed is not None:
                prefix_rows=mixed.table.shape[0]
                if (not 0<prefix_rows<len(batch.segments)
                        or any(s.start!=i or s.query_length!=1 or s.past_length<=0
                               for i,s in enumerate(batch.segments[:prefix_rows]))):
                    raise ValueError("Invalid mixed block-table decode prefix")
                # Keep all QKV/MLP/out projection GEMMs packed. Only the
                # attention step changes for independently owned decode rows.
                # Canonical Q strides avoid recompiling for every prefill size.
                outputs.append(decode_attention(q[:,:,:prefix_rows,:].contiguous(),
                                                cache,layer_idx,mixed))

            direct_prefill=getattr(batch,"mixed_prefill_metadata",None)
            prefill_start=len(batch.segments)
            if direct_prefill is not None:
                prefill_start=len(batch.segments)-direct_prefill.descriptors.shape[0]
                if (not 0<=prefill_start<len(batch.segments)
                        or (mixed is not None and prefix_rows!=prefill_start)
                        or (mixed is None and os.environ.get(
                            "ISOCLINE_INFER_EXPERIMENTAL_EXTENDED_PREFILL","0")!="1")
                        or direct_prefill.tokens!=num_tokens-prefill_start
                        or any(s.start!=i or s.query_length!=1 or s.past_length<=0
                               for i,s in enumerate(batch.segments[:prefill_start]))):
                    raise ValueError("Invalid direct prefill suffix")

            # Coalesce adjacent equal-length cold requests only. The
            # experimental route never changes historical KV attention.
            mode = os.environ.get("ISOCLINE_INFER_BATCH_PREFILL", "off")
            if mode != "off":
                from isocline_infer.models.batched_prefill import enabled, runs, group_attention
                eligible = enabled(mode, q, cache)
            else:
                eligible = False
            groups = (runs(batch.segments, num_tokens) if eligible else
                      ((i, i+1, None) for i in range(len(batch.segments))))
            if direct_prefill is not None:
                # The small non-native decode prefix must still use the
                # original independent per-request attention; its output
                # precedes the tiled prefill suffix.
                groups=((i,i+1,None) for i in range(prefix_rows,prefill_start))
            for first, last, width in groups:
                if first<prefix_rows:
                    if last>prefix_rows:
                        raise ValueError("Prefill group overlaps mixed decode prefix")
                    continue
                segment = batch.segments[first]
                if width is not None:
                    outputs.append(group_attention(q, k, v, segment.start,
                        batch.segments[last-1].end, width, mode))
                    continue

                q_segment = q[
                    :, :, segment.start:segment.end, :
                ]

                if segment.past_length == 0:

                    # Initial prefill chunk.
                    k_segment = k[
                        :, :, segment.start:segment.end, :
                    ]

                    v_segment = v[
                        :, :, segment.start:segment.end, :
                    ]

                else:

                    k_segment, v_segment = cache.gather(
                        layer_idx,
                        segment.read_slots
                    )

                # M6A: opt-in memory-efficient packed prefill. Preserve
                # the exact existing path for single-token decode.
                if segment.query_length > 1:
                    from isocline_infer.models.prefill_policy import packed_prefill_attention
                    result = packed_prefill_attention(q_segment, k_segment, v_segment, cache)
                else:
                    result = grouped_attention(
                        q_segment,
                        k_segment,
                        v_segment,
                        causal=True
                    )

                outputs.append(result)

            if direct_prefill is not None:
                from isocline_infer.kernels.mixed_prefill_gqa import mixed_prefill_gqa
                outputs.append(mixed_prefill_gqa(q[:,:,prefill_start:,:].contiguous(),
                    cache.keys[layer_idx],cache.values[layer_idx],direct_prefill))

            output = torch.cat(
                outputs,
                dim=-2
            )

        output = output.transpose(
            1, 2
        ).contiguous()

        output = output.reshape(
            1,
            num_tokens,
            self.hidden_size
        )

        return self.o_proj(output)




def static_scaled_dot_product_attention(
    q,
    k,
    v,
    query_positions,
    key_positions
):
    """
    q: [B, H, T_q, D]
    k: [B, H, capacity, D]
    v: [B, H, capacity, D]

    query_positions: [T_q]
    key_positions: [capacity]
    """

    if fp32_attention_enabled():
        return stable_static_attention(q, k, v, query_positions, key_positions)
    scores = torch.matmul(
        q,
        k.transpose(-2, -1)
    ) / math.sqrt(q.shape[-1])

    # Mask future and unoccupied cache slots.
    mask = (
        key_positions.unsqueeze(0)
        >
        query_positions.unsqueeze(-1)
    )

    scores = scores.masked_fill(
        mask,
        float("-inf")
    )

    probabilities = torch.softmax(
        scores.float(),
        dim=-1
    ).to(q.dtype)

    return torch.matmul(
        probabilities,
        v
    )
