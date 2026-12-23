
from dataclasses import dataclass


@dataclass(frozen=True)
class ServerConfig:

    model_path: str = "models/qwen-0.5b"

    model_name: str = "qwen2.5-0.5b"

    host: str = "127.0.0.1"

    port: int = 8000

    num_blocks: int = 1024

    block_size: int = 16

    max_running_requests: int = 32

    max_batched_tokens: int = 256

    prefill_chunk_size: int = 128

    max_pending_requests: int = 64

    max_stream_buffer: int = 64

    max_prompt_tokens: int = 4096

    max_output_tokens: int = 1024

    # Allow longer generations during scaling experiments.
    request_timeout_seconds: float = 180.0

    # Enable automatic prefix reuse across requests.
    enable_prefix_cache: bool = True

    # Limit on prompt plus output tokens per request; 0 means no extra limit.
    max_total_tokens: int = 0
