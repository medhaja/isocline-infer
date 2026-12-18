
import json
from pathlib import Path

from transformers import AutoTokenizer


class Tokenizer:

    def __init__(self, model_path):

        self.model_path = Path(model_path)

        self.tokenizer = AutoTokenizer.from_pretrained(
            str(model_path),
            local_files_only=True
        )

        self.stop_token_ids = set()

        if self.tokenizer.eos_token_id is not None:

            self.stop_token_ids.add(
                self.tokenizer.eos_token_id
            )

        # Some models define multiple EOS tokens.
        generation_config = (
            self.model_path
            / "generation_config.json"
        )

        if generation_config.exists():

            with open(generation_config) as f:
                config = json.load(f)

            eos = config.get("eos_token_id", [])

            if isinstance(eos, int):
                eos = [eos]

            if eos is not None:
                self.stop_token_ids.update(eos)

    def encode(self, text):

        return self.tokenizer.encode(
            text,
            add_special_tokens=False
        )

    def decode(self, token_ids):

        return self.tokenizer.decode(
            token_ids,
            skip_special_tokens=True
        )

    def encode_chat(self, messages):

        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )

        return self.encode(prompt)

    def is_stop_token(self, token_id):

        return token_id in self.stop_token_ids

    @property
    def vocab_size(self):

        return len(self.tokenizer)
