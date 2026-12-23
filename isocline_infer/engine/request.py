import time

from dataclasses import dataclass, field

from isocline_infer.memory.sequence import SequenceState


@dataclass
class InferenceRequest:

    request_id: str

    prompt_tokens: list[int]

    max_new_tokens: int = 128

    ignore_eos: bool = False

    output_tokens: list[int] = field(
        default_factory=list
    )

    state: SequenceState | None = None

    status: str = "waiting"

    finish_reason: str | None = None

    arrival_time: float = field(
        default_factory=time.perf_counter
    )

    first_scheduled_time: float | None = None

    first_token_time: float | None = None

    finish_time: float | None = None

    token_times: list[float] = field(
        default_factory=list
    )

    preemptions: int = 0

    reused_tokens: int = 0

    computed_work: int = 0

    # Tokens sampled by queued GPU steps that the CPU has not read yet.
    inflight: int = 0

    @property
    def known_tokens(self):

        return self.prompt_tokens + self.output_tokens

    @property
    def computed_length(self):

        return (
            self.state.length
            if self.state is not None
            else 0
        )

    @property
    def pending_tokens(self):

        # Counted without joining the lists; called several times per step.
        return (
            len(self.prompt_tokens)
            + len(self.output_tokens)
            + self.inflight
            - self.computed_length
        )

    @property
    def is_decode(self):

        return (
            len(self.output_tokens) + self.inflight > 0
            and self.pending_tokens == 1
        )

    def metrics(self):

        ttft_ms = None

        if self.first_token_time is not None:

            ttft_ms = (
                self.first_token_time - self.arrival_time
            ) * 1000

        queue_ms = None

        if self.first_scheduled_time is not None:

            queue_ms = (
                self.first_scheduled_time
                - self.arrival_time
            ) * 1000

        latency_ms = None

        if self.finish_time is not None:

            latency_ms = (
                self.finish_time - self.arrival_time
            ) * 1000

        tpot_ms = None

        if len(self.token_times) > 1:

            tpot_ms = (
                self.token_times[-1]
                - self.token_times[0]
            ) * 1000 / (len(self.token_times) - 1)

        return {
            "request_id": self.request_id,
            "status": self.status,
            "prompt_tokens": len(self.prompt_tokens),
            "output_tokens": len(self.output_tokens),
            "queue_ms": queue_ms,
            "ttft_ms": ttft_ms,
            "tpot_ms": tpot_ms,
            "latency_ms": latency_ms,
            "preemptions": self.preemptions,
            "reused_tokens": self.reused_tokens,
            "computed_work": self.computed_work
        }