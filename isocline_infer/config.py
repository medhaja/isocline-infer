
import json

from dataclasses import dataclass, fields
from pathlib import Path


@dataclass
class ModelConfig:

    vocab_size: int = 151936

    hidden_size: int = 896

    intermediate_size: int = 4864

    num_hidden_layers: int = 24

    num_attention_heads: int = 14

    num_key_value_heads: int = 2

    rms_norm_eps: float = 1e-6

    rope_theta: float = 1000000.0

    max_position_embeddings: int = 32768

    tie_word_embeddings: bool = True

    eos_token_id: int = 151645

    @property
    def head_dim(self):

        return (
            self.hidden_size
            // self.num_attention_heads
        )

    @classmethod
    def from_pretrained(cls, model_path):

        config_path = (
            Path(model_path) / "config.json"
        )

        with open(config_path) as f:
            config = json.load(f)

        valid_fields = {
            field.name for field in fields(cls)
        }

        filtered = {
            key: value
            for key, value in config.items()
            if key in valid_fields
        }

        return cls(**filtered)
