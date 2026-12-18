import json

from tokenizers.decoders import DecodeStream


def decode_text(tokenizer, token_ids):

    return tokenizer.tokenizer.decode(
        token_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False
    )


class IncrementalDetokenizer:

    def __init__(self, tokenizer):

        self.tokenizer = tokenizer

        self.backend = (
            tokenizer.tokenizer.backend_tokenizer
        )

        self.decoder = DecodeStream(
            skip_special_tokens=True
        )

        self.token_ids = []

        self.emitted = ""

    def push(self, token_id):

        self.token_ids.append(token_id)

        delta = self.decoder.step(
            self.backend,
            token_id
        ) or ""

        self.emitted += delta

        return delta

    def finish(self):

        # Reconcile any buffered final characters.
        final_text = decode_text(
            self.tokenizer,
            self.token_ids
        )

        if not final_text.startswith(self.emitted):

            raise RuntimeError(
                "Incremental detokenization mismatch"
            )

        delta = final_text[len(self.emitted):]

        self.emitted += delta

        return delta


def sse(data):

    return (
        "data: "
        + json.dumps(
            data,
            ensure_ascii=False
        )
        + "\n\n"
    )


def usage(prompt_tokens, completion_tokens):

    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": (
            prompt_tokens + completion_tokens
        )
    }