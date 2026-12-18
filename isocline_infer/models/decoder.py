
from torch import nn

from isocline_infer.config import ModelConfig

from isocline_infer.models.attention import Attention

from isocline_infer.models.normalization import RMSNorm

from isocline_infer.models.mlp import SwiGLU
from isocline_infer.models.residual_norm import residual_rmsnorm


class DecoderLayer(nn.Module):

    def __init__(self, config: ModelConfig):

        super().__init__()

        self.input_layernorm = RMSNorm(
            config.hidden_size,
            eps=config.rms_norm_eps
        )

        self.self_attn = Attention(
            hidden_size=config.hidden_size,
            num_heads=config.num_attention_heads,
            num_kv_heads=config.num_key_value_heads,
            rope_base=config.rope_theta
        )

        self.post_attention_layernorm = RMSNorm(
            config.hidden_size,
            eps=config.rms_norm_eps
        )

        self.mlp = SwiGLU(
            hidden_size=config.hidden_size,
            intermediate_size=config.intermediate_size
        )

    
    def forward(
        self,
        x,
        position_ids=None,
        past_key_value=None,
        use_cache=False
    ):

        residual = x

        x = self.input_layernorm(x)

        attention_result = self.self_attn(
            x,
            position_ids=position_ids,
            past_key_value=past_key_value,
            use_cache=use_cache
        )

        if use_cache:

            x, present_key_value = attention_result

        else:

            x = attention_result

        residual, x = residual_rmsnorm(
            x,
            residual,
            self.post_attention_layernorm,
        )

        x = self.mlp(x)

        x = residual + x

        if use_cache:
            return x, present_key_value

        return x
    

    def forward_static(
        self,
        x,
        cache,
        layer_idx,
        positions,
        is_prefill=False
    ):

        residual = x

        x = self.input_layernorm(x)

        x = self.self_attn.forward_static(

            x,

            cache=cache,

            layer_idx=layer_idx,

            positions=positions,

            is_prefill=is_prefill
        )

        residual, x = residual_rmsnorm(
            x,
            residual,
            self.post_attention_layernorm,
        )

        x = self.mlp(x)

        x = residual + x

        return x
    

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

        residual = x

        x = self.input_layernorm(x)

        x = self.self_attn.forward_paged(
            x,
            cache=cache,
            layer_idx=layer_idx,
            positions=positions,
            write_slots=write_slots,
            read_slots=read_slots,
            is_prefill=is_prefill
        )

        residual, x = residual_rmsnorm(
            x,
            residual,
            self.post_attention_layernorm,
        )

        x = self.mlp(x)

        return residual + x

    def forward_batch(
        self,
        x,
        cache,
        layer_idx,
        batch,
        decode_metadata=None
    ):

        residual = x

        x = self.input_layernorm(x)

        x = self.self_attn.forward_batch(
            x,
            cache,
            layer_idx,
            batch,
            decode_metadata=decode_metadata
        )

        residual, x = residual_rmsnorm(
            x,
            residual,
            self.post_attention_layernorm,
        )

        x = self.mlp(x)

        return residual + x