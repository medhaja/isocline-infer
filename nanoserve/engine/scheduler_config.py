from dataclasses import dataclass


@dataclass(frozen=True)
class SchedulerConfig:

    max_running_requests: int = 8

    max_batched_tokens: int = 256

    prefill_chunk_size: int = 128

    enable_prefix_cache: bool = True

    enable_preemption: bool = True

    def __post_init__(self):

        if self.max_running_requests <= 0:
            raise ValueError("Invalid request capacity")

        if self.max_batched_tokens <= 0:
            raise ValueError("Invalid token budget")

        if self.prefill_chunk_size <= 0:
            raise ValueError("Invalid prefill chunk size")

        if (
            self.max_running_requests
            > self.max_batched_tokens
        ):
            raise ValueError(
                "Token budget must accommodate active requests"
            )