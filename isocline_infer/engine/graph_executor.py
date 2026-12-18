
import time

import torch

from isocline_infer.engine.static_executor import (
    StaticModelExecutor
)

from isocline_infer.engine.graph_sampler import (
    SamplingConfig,
    graph_sample
)


class CUDAGraphExecutor:

    def __init__(
        self,
        model,
        capacity=4096,
        sampling_config=None,
        mode="graph_full"
    ):

        if mode not in {
            "eager",
            "graph_model",
            "graph_full"
        }:
            raise ValueError("Invalid execution mode")

        if capacity < 8:
            raise ValueError("Capacity must be >= 8")

        self.model = model
        self.mode = mode

        self.sampling_config = (
            sampling_config or SamplingConfig()
        )

        self.executor = StaticModelExecutor(
            model,
            capacity=capacity,
            batch_size=1
        )

        self.cache = self.executor.cache

        self.device = self.executor.device

        if self.device.type != "cuda":
            raise ValueError("CUDA is required")

        self.capacity = capacity

        self.static_input = torch.zeros(
            (1, 1),
            device=self.device,
            dtype=torch.long
        )

        self.output_tokens = torch.zeros(
            capacity + 1,
            device=self.device,
            dtype=torch.long
        )

        self.output_position = torch.zeros(
            1,
            device=self.device,
            dtype=torch.long
        )

        self.graph = None

        self.static_logits = None

        self.capture_ms = 0.0

        self.capture_count = 0

        self.started = False

        if self.mode != "eager":

            self.capture()

    def feedback(self, logits):

        # Sample the next token on the GPU.
        next_token = graph_sample(
            logits[:, -1, :],
            self.sampling_config
        )

        # Append sampled token to output history.
        self.output_tokens.index_copy_(
            0,
            self.output_position,
            next_token.reshape(-1)
        )

        # Prepare input for the next replay.
        self.static_input.copy_(next_token)

        # Advance generated output count.
        self.output_position.add_(1)

    def full_decode_core(self):

        logits = self.executor.decode_core(
            self.static_input
        )

        self.feedback(logits)

    def model_decode_core(self):

        return self.executor.decode_core(
            self.static_input
        )

    @torch.inference_mode()
    def capture(self):

        if self.graph is not None:
            return

        torch.cuda.synchronize(self.device)

        start = time.perf_counter()

        dummy_prompt = torch.ones(
            (1, 1),
            device=self.device,
            dtype=torch.long
        )

        self.prefill(dummy_prompt)

        # Warm up all operations before capture.
        stream = torch.cuda.Stream(
            device=self.device
        )

        stream.wait_stream(
            torch.cuda.current_stream(self.device)
        )

        with torch.cuda.stream(stream):

            for _ in range(5):

                if self.mode == "graph_full":

                    self.full_decode_core()

                else:

                    logits = self.model_decode_core()

                    self.feedback(logits)

        torch.cuda.current_stream(
            self.device
        ).wait_stream(stream)

        torch.cuda.synchronize(self.device)

        # Restore initial state before capture.
        self.prefill(dummy_prompt)

        torch.cuda.synchronize(self.device)

        self.graph = torch.cuda.CUDAGraph()

        with torch.cuda.graph(self.graph):

            if self.mode == "graph_full":

                self.full_decode_core()

            else:

                self.static_logits = (
                    self.model_decode_core()
                )

        torch.cuda.synchronize(self.device)

        # Reset mutable state without changing
        # the backing memory addresses.
        self.reset()

        torch.cuda.synchronize(self.device)

        self.capture_count += 1

        self.capture_ms = (
            time.perf_counter() - start
        ) * 1000

    @torch.inference_mode()
    def reset(self):

        self.executor.reset()

        self.static_input.zero_()

        self.output_tokens.zero_()

        self.output_position.zero_()

        self.started = False

    @torch.inference_mode()
    def prefill(self, input_ids):

        logits = self.executor.prefill(
            input_ids
        )

        self.output_position.zero_()

        # Select first generated token directly
        # from prefill logits.
        self.feedback(logits)

        self.started = True

    @torch.inference_mode()
    def replay_steps(self, num_steps):

        if not self.started:
            raise RuntimeError(
                "Prefill must run first"
            )

        if num_steps < 0:
            raise ValueError(
                "Invalid number of steps"
            )

        # Host-side bounds checking.
        self.cache.ensure_capacity(num_steps)

        for _ in range(num_steps):

            if self.mode == "eager":

                self.full_decode_core()

            elif self.mode == "graph_model":

                self.graph.replay()

                self.feedback(
                    self.static_logits
                )

            else:

                self.graph.replay()

            # Host bookkeeping is deliberately
            # outside the captured region.
            self.cache.advance_host(1)

    @torch.inference_mode()
    def read_outputs(self, start, end):

        if not self.started:
            raise RuntimeError("No active request")

        if not 0 <= start <= end <= self.capacity + 1:

            raise ValueError("Invalid output range")

        # Synchronizes only when the host
        # explicitly requests generated tokens.
        return self.output_tokens[
            start:end
        ].tolist()
