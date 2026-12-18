
from collections import deque
from dataclasses import dataclass, field

import torch

from isocline_infer.engine.graph_sampler import (
    SamplingConfig,
    graph_sample
)


@dataclass
class GenerationRequest:

    request_id: str

    prompt_tokens: list[int]

    max_new_tokens: int = 32

    output_tokens: list[int] = field(
        default_factory=list
    )

    finish_reason: str | None = None


class PagedGenerator:

    def __init__(
        self,
        executor,
        tokenizer,
        sampling_config=None
    ):

        self.executor = executor
        self.tokenizer = tokenizer

        self.sampling_config = (
            sampling_config or SamplingConfig()
        )

    def _sample(self, logits):

        token = graph_sample(
            logits[:, -1, :],
            self.sampling_config
        )

        return token.item()

    def _finished(self, request):

        if (
            request.output_tokens[-1]
            in self.tokenizer.stop_token_ids
        ):

            request.finish_reason = "stop"

            return True

        if (
            len(request.output_tokens)
            >= request.max_new_tokens
        ):

            request.finish_reason = "length"

            return True

        return False

    @torch.inference_mode()
    def generate_many(self, requests):

        requests = list(requests)

        # Validate inputs before allocating.
        seen = set()
        required_blocks = 0

        block_size = self.executor.cache.block_size

        for request in requests:

            if request.request_id in seen:

                raise ValueError("Duplicate request ID")

            seen.add(request.request_id)

            if not request.prompt_tokens:

                raise ValueError("Empty prompt")

            if request.max_new_tokens <= 0:

                raise ValueError("Invalid output limit")

            maximum_length = (

                len(request.prompt_tokens)

                + request.max_new_tokens - 1
            )

            if maximum_length > (
                self.executor.model.config
                .max_position_embeddings
            ):

                raise ValueError("Context limit exceeded")

            required_blocks += (

                maximum_length + block_size - 1

            ) // block_size

        # Conservative admission policy:
        # admit only workloads that can complete
        # even if every request reaches its limit.
        if required_blocks > (
            self.executor.cache.allocator.num_free
        ):

            raise RuntimeError(
                "Insufficient blocks for admitted workload"
            )

        active = deque()

        owned_states = []

        try:

            # PREFILL all admitted requests.
            for request in requests:

                request.output_tokens.clear()

                request.finish_reason = None

                state = self.executor.create_request(
                    request.request_id
                )

                owned_states.append(state)

                input_ids = torch.tensor(

                    [request.prompt_tokens],

                    device=self.executor.device,

                    dtype=torch.long
                )

                logits = self.executor.prefill(
                    state,
                    input_ids
                )

                token = self._sample(logits)

                request.output_tokens.append(
                    token
                )

                if self._finished(request):

                    self.executor.release_request(
                        state
                    )

                else:

                    active.append(
                        (request, state)
                    )

            # Round-robin incremental decoding.
            while active:

                request, state = active.popleft()

                input_ids = torch.tensor(

                    [[request.output_tokens[-1]]],

                    device=self.executor.device,

                    dtype=torch.long
                )

                logits = self.executor.decode(
                    state,
                    input_ids
                )

                token = self._sample(logits)

                request.output_tokens.append(
                    token
                )

                if self._finished(request):

                    self.executor.release_request(
                        state
                    )

                else:

                    active.append(
                        (request, state)
                    )

        finally:

            # Prevent KV memory leaks if
            # generation raises an exception.
            for state in owned_states:

                if not state.closed:

                    self.executor.release_request(
                        state
                    )

        return {

            request.request_id: {

                "text": self.tokenizer.decode(
                    request.output_tokens
                ),

                "token_ids": request.output_tokens.copy(),

                "finish_reason": request.finish_reason

            }

            for request in requests
        }
