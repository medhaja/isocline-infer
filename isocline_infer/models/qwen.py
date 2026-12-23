import os
import torch
from torch import nn
from isocline_infer.config import ModelConfig
from isocline_infer.models.decoder import DecoderLayer
from isocline_infer.models.paged_attention import prepare_decode_batch
from isocline_infer.models.normalization import RMSNorm
from isocline_infer.memory.dynamic_cache import DynamicKVCache

class QwenModel(nn.Module):

    def __init__(self, config: ModelConfig):

        super().__init__()

        self.config = config

        self.embed_tokens = nn.Embedding(
            config.vocab_size,
            config.hidden_size
        )

        self.layers = nn.ModuleList(
            [
                DecoderLayer(config)
                for _ in range(
                    config.num_hidden_layers
                )
            ]
        )

        self.norm = RMSNorm(
            config.hidden_size,
            eps=config.rms_norm_eps
        )

    
    def forward(
        self,
        input_ids,
        position_ids=None,
        past_key_values=None,
        use_cache=False
    ):

        batch, seq_len = input_ids.shape

        if seq_len == 0:
            raise ValueError("Empty input sequence")

        if past_key_values is not None:

            if len(past_key_values.layers) != len(self.layers):

                raise ValueError(
                    "Incorrect number of cached layers"
                )

            past_len = past_key_values.seq_len

        else:

            past_len = 0

        total_len = past_len + seq_len

        if total_len > self.config.max_position_embeddings:

            raise ValueError(
                "Maximum context length exceeded"
            )

        if position_ids is None:

            position_ids = torch.arange(
                past_len,
                total_len,
                device=input_ids.device
            ).expand(batch, -1)

        hidden_states = self.embed_tokens(
            input_ids
        )

        present_key_values = []

        for layer_idx, layer in enumerate(self.layers):

            layer_cache = (

                past_key_values.layers[layer_idx]

                if past_key_values is not None

                else None
            )

            result = layer(

                hidden_states,

                position_ids=position_ids,

                past_key_value=layer_cache,

                use_cache=use_cache
            )

            if use_cache:

                hidden_states, present = result

                present_key_values.append(present)

            else:

                hidden_states = result

        hidden_states = self.norm(hidden_states)

        if use_cache:

            return (
                hidden_states,
                DynamicKVCache(present_key_values)
            )

        return hidden_states
    
    def forward_static(
        self,
        input_ids,
        cache,
        positions,
        is_prefill=False
    ):

        hidden_states = self.embed_tokens(
            input_ids
        )

        for layer_idx, layer in enumerate(
            self.layers
        ):

            hidden_states = layer.forward_static(

                hidden_states,

                cache=cache,

                layer_idx=layer_idx,

                positions=positions,

                is_prefill=is_prefill
            )

        return self.norm(hidden_states)
    

    def forward_paged(
        self,
        input_ids,
        cache,
        positions,
        write_slots,
        read_slots,
        is_prefill=False
    ):

        hidden_states = self.embed_tokens(
            input_ids
        )

        for layer_idx, layer in enumerate(
            self.layers
        ):

            hidden_states = layer.forward_paged(

                hidden_states,

                cache=cache,

                layer_idx=layer_idx,

                positions=positions,

                write_slots=write_slots,

                read_slots=read_slots,

                is_prefill=is_prefill
            )

        return self.norm(hidden_states)
    def forward_batch(self, batch, cache, decode_metadata=None):

        if decode_metadata is None:
            from isocline_infer.models.block_table_decode import FLAG
            from isocline_infer.models.attention_precision import fp32_attention_enabled
            if (os.environ.get(FLAG,"0")=="1" and not torch.is_grad_enabled()
                    and not fp32_attention_enabled()):
                decode_metadata = getattr(batch,"block_decode_metadata",None)
        if decode_metadata is None:
            if os.environ.get("ISOCLINE_INFER_VECTORIZED_DECODE", "0") == "1":
                chunked = False
                if os.environ.get("ISOCLINE_INFER_CHUNKED_DECODE", "0") == "1":
                    from isocline_infer.memory.paged_cache import PagedKVCache
                    chunked = (type(cache) is PagedKVCache and cache.dtype == torch.float16
                               and cache.device.type == "cuda" and not torch.is_grad_enabled())
                alignment=int(os.environ.get("ISOCLINE_INFER_CHUNKED_DECODE_ALIGNMENT","1")) if chunked else 1
                decode_metadata = prepare_decode_batch(batch, chunked=chunked,chunk_alignment=alignment)

        hidden_states = self.embed_tokens(
            batch.input_ids
        )

        from isocline_infer.models.prefill_rope import mode_for,decode_mode_for,prepare
        rope_mode=mode_for(batch)
        decode_rope=decode_mode_for(batch,decode_metadata)
        if decode_rope!="off":
            if rope_mode!="off":
                raise ValueError("Conflicting RoPE modes")
            rope_mode=decode_rope
        if rope_mode!="off":
            if (decode_metadata is not None and decode_rope=="off") or getattr(batch,"prefill_rope",None) is not None:
                raise ValueError("Unexpected shared RoPE state")
            batch.prefill_rope=prepare(self,batch,hidden_states,rope_mode,decode=decode_rope!="off")
        try:
            for layer_idx, layer in enumerate(self.layers):
                hidden_states = layer.forward_batch(
                    hidden_states,cache,layer_idx,batch,decode_metadata=decode_metadata
                )
        finally:
            if rope_mode!="off":
                batch.prefill_rope=None

        if decode_rope!="off":
            self._decode_rope_batches=getattr(self,"_decode_rope_batches",0)+1
        elif rope_mode!="off":
            self._prefill_rope_batches=getattr(self,"_prefill_rope_batches",0)+1
        return self.norm(hidden_states)



class QwenForCausalLM(nn.Module):

    def __init__(self, config: ModelConfig):

        super().__init__()

        self.config = config

        self.model = QwenModel(config)

        self.lm_head = nn.Linear(
            config.hidden_size,
            config.vocab_size,
            bias=False
        )

        if config.tie_word_embeddings:
            self.tie_weights()

    def tie_weights(self):

        self.lm_head.weight = (
            self.model.embed_tokens.weight
        )

    
    def forward(
        self,
        input_ids,
        position_ids=None,
        last_token_only=False,
        past_key_values=None,
        use_cache=False
    ):

        result = self.model(

            input_ids,

            position_ids=position_ids,

            past_key_values=past_key_values,

            use_cache=use_cache
        )

        if use_cache:

            hidden_states, present_key_values = result

        else:

            hidden_states = result

        if last_token_only:

            hidden_states = hidden_states[:, -1:, :]

        logits = self.lm_head(hidden_states)

        if use_cache:

            return logits, present_key_values

        return logits
    

    def forward_static(
        self,
        input_ids,
        cache,
        positions,
        is_prefill=False,
        last_token_only=True
    ):

        hidden_states = self.model.forward_static(

            input_ids,

            cache=cache,

            positions=positions,

            is_prefill=is_prefill
        )

        if last_token_only:

            hidden_states = (
                hidden_states[:, -1:, :]
            )

        return self.lm_head(
            hidden_states
        )
    

    def forward_paged(
        self,
        input_ids,
        cache,
        positions,
        write_slots,
        read_slots,
        is_prefill=False,
        last_token_only=True
    ):

        hidden_states = self.model.forward_paged(

            input_ids,

            cache=cache,

            positions=positions,

            write_slots=write_slots,

            read_slots=read_slots,

            is_prefill=is_prefill
        )

        if last_token_only:

            hidden_states = (
                hidden_states[:, -1:, :]
            )

        return self.lm_head(hidden_states)
    def forward_batch(self, batch, cache, decode_metadata=None):

        hidden_states = self.model.forward_batch(
            batch,
            cache,
            decode_metadata=decode_metadata
        )

        # Select the final position of each segment.
        hidden_states = hidden_states[0].index_select(
            0,
            batch.last_indices
        )

        return self.lm_head(hidden_states)