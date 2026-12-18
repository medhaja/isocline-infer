
import time
from dataclasses import dataclass

import torch

from isocline_infer.engine.executor import ModelExecutor
from isocline_infer.engine.sampler import sample


@dataclass
class GenerationResult:

    token_ids: list[int]

    text: str

    prompt_tokens: int

    generated_tokens: int

    ttft_ms: float

    total_latency_ms: float

    tokens_per_second: float

    tpot_ms: float

    finish_reason: str


class Generator:

    def __init__(self, model, tokenizer):

        self.model = model
        self.tokenizer = tokenizer

        self.executor = ModelExecutor(model)

        self.device = next(
            model.parameters()
        ).device

    @torch.inference_mode()
    def generate(
        self,
        prompt_tokens,
        max_new_tokens=128,
        temperature=0.0,
        top_k=0,
        top_p=1.0,
        seed=None,
        use_cache=False
    ):

        if not prompt_tokens:
            raise ValueError("Prompt cannot be empty")

        if max_new_tokens <= 0:
            raise ValueError(
                "max_new_tokens must be positive"
            )

        max_context = (
            self.model.config.max_position_embeddings
        )

        if len(prompt_tokens) + max_new_tokens > max_context:
            raise ValueError(
                "Requested generation exceeds context limit"
            )

        input_ids = torch.tensor(
            [prompt_tokens],
            device=self.device,
            dtype=torch.long
        )

        random_generator = None

        if seed is not None:

            random_generator = torch.Generator(
                device=self.device
            ).manual_seed(seed)

        output_tokens = []

        finish_reason = "length"

        ttft = 0.0

        torch.cuda.synchronize(self.device)

        start = time.perf_counter()

        # Initialize KV cache and next token.
        cache = None
        next_token = None

        for step in range(max_new_tokens):

            if use_cache:

                if step == 0:

                    # PREFILL: Process the entire prompt.
                    logits, cache = self.executor.prefill(
                        input_ids
                    )

                else:

                    # DECODE: Process only the latest token.
                    logits, cache = self.executor.decode(
                        next_token,
                        cache
                    )

            else:

                # Original uncached baseline.
                logits = self.model(
                    input_ids,
                    last_token_only=True
                )

            next_token = sample(
                logits[:, -1, :],
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                generator=random_generator
            )

            # item() synchronizes the sampled token
            # back to the CPU.
            token_id = next_token.item()

            output_tokens.append(token_id)

            if step == 0:

                ttft = time.perf_counter() - start

            if self.tokenizer.is_stop_token(token_id):

                finish_reason = "stop"
                break

            # Only the uncached baseline requires
            # the complete token sequence.
            if not use_cache:

                input_ids = torch.cat(
                    [input_ids, next_token],
                    dim=1
                )

        torch.cuda.synchronize(self.device)

        total_time = time.perf_counter() - start

        generated_count = len(output_tokens)

        tpot = 0.0

        if generated_count > 1:

            tpot = (
                (total_time - ttft)
                / (generated_count - 1)
            )

        text = self.tokenizer.decode(
            output_tokens
        )

        return GenerationResult(

            token_ids=output_tokens,

            text=text,

            prompt_tokens=len(prompt_tokens),

            generated_tokens=generated_count,

            ttft_ms=ttft * 1000,

            total_latency_ms=total_time * 1000,

            tokens_per_second=(
                generated_count / total_time
            ),

            tpot_ms=tpot * 1000,

            finish_reason=finish_reason
        )
