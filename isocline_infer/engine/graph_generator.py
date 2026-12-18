
import math
import time

from dataclasses import dataclass

import torch


@dataclass
class GraphGenerationResult:

    token_ids: list[int]
    text: str

    prompt_tokens: int
    generated_tokens: int
    executed_tokens: int
    discarded_tokens: int

    ttft_ms: float
    tpot_ms: float

    total_latency_ms: float
    engine_latency_ms: float

    tokens_per_second: float
    decode_tokens_per_second: float

    poll_intervals_ms: list[float]

    finish_reason: str

    capture_ms: float
    capture_count: int


class GraphGenerator:

    def __init__(self, executor, tokenizer):

        self.executor = executor
        self.tokenizer = tokenizer

    @torch.inference_mode()
    def generate(
        self,
        prompt_tokens,
        max_new_tokens=128,
        poll_interval=8,
        ignore_eos=False,
        seed=None
    ):

        if not prompt_tokens:
            raise ValueError("Empty prompt")

        if max_new_tokens <= 0:
            raise ValueError("Invalid output length")

        if poll_interval <= 0:
            raise ValueError("Invalid polling interval")

        # The last sampled token does not
        # require another KV cache write.
        required_capacity = (
            len(prompt_tokens)
            + max_new_tokens
            - 1
        )

        if required_capacity > self.executor.capacity:

            raise ValueError(
                "Requested generation exceeds "
                "KV cache capacity"
            )

        torch.cuda.synchronize(
            self.executor.device
        )

        start = time.perf_counter()

        if seed is not None:

            # Single-request experimental runtime.
            # This changes global PyTorch RNG state.
            torch.manual_seed(seed)

        input_ids = torch.tensor(
            [prompt_tokens],
            device=self.executor.device,
            dtype=torch.long
        )

        # Prefill and sample the first token.
        self.executor.prefill(input_ids)

        output = self.executor.read_outputs(
            0, 1
        )

        first_token_time = time.perf_counter()

        ttft = first_token_time - start

        last_poll_time = first_token_time

        generated = 1

        executed = 1

        intervals = []

        finish_reason = "length"

        stop_ids = (
            set()
            if ignore_eos
            else self.tokenizer.stop_token_ids
        )

        if output[0] in stop_ids:

            finish_reason = "stop"

        else:

            while generated < max_new_tokens:

                steps = min(

                    poll_interval,

                    max_new_tokens - generated
                )

                # GPU feedback remains inside
                # the captured graph.
                self.executor.replay_steps(
                    steps
                )

                executed += steps

                # Read the generated chunk.
                chunk = self.executor.read_outputs(

                    generated,

                    generated + steps
                )

                now = time.perf_counter()

                intervals.append(
                    (now - last_poll_time) * 1000
                )

                last_poll_time = now

                stopped = False

                for token_id in chunk:

                    output.append(token_id)

                    if token_id in stop_ids:

                        finish_reason = "stop"

                        stopped = True

                        break

                generated = len(output)

                if stopped:
                    break

        engine_end = time.perf_counter()

        engine_elapsed = engine_end - start

        decode_elapsed = (
            engine_end - first_token_time
        )

        generated = len(output)

        if generated > 1:

            tpot = (
                decode_elapsed
                / (generated - 1)
            )

            decode_tps = (
                (generated - 1)
                / decode_elapsed
            )

        else:

            tpot = 0.0

            decode_tps = 0.0

        text = self.tokenizer.decode(output)

        total_elapsed = (
            time.perf_counter() - start
        )

        return GraphGenerationResult(

            token_ids=output,

            text=text,

            prompt_tokens=len(prompt_tokens),

            generated_tokens=generated,

            executed_tokens=executed,

            discarded_tokens=executed-generated,

            ttft_ms=ttft * 1000,

            tpot_ms=tpot * 1000,

            total_latency_ms=total_elapsed * 1000,

            engine_latency_ms=engine_elapsed * 1000,

            tokens_per_second=generated / total_elapsed,

            decode_tokens_per_second=decode_tps,

            poll_intervals_ms=intervals,

            finish_reason=finish_reason,

            capture_ms=self.executor.capture_ms,

            capture_count=self.executor.capture_count
        )

    def generate_chat(
        self,
        messages,
        **kwargs
    ):

        tokens = self.tokenizer.encode_chat(
            messages
        )

        return self.generate(
            tokens,
            **kwargs
        )
