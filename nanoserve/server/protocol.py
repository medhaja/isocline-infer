import asyncio
import queue
import time
import threading

from concurrent.futures import Future
from dataclasses import dataclass, field


class InferenceError(RuntimeError):

    def __init__(self, message, code="inference_error"):
        super().__init__(message)
        self.code = code


@dataclass
class InferenceResult:

    request_id: str

    token_ids: list[int]

    prompt_tokens: int

    finish_reason: str

    metrics: dict


class NotifyingTokenQueue(queue.Queue):
    """Bounded, thread-safe FIFO; notify only after successful publication."""

    def __init__(self, maxsize, notify):
        super().__init__(maxsize=maxsize)
        self._notify = notify

    def put(self, item, block=True, timeout=None):
        super().put(item, block=block, timeout=timeout)
        self._notify()


@dataclass
class RequestHandle:

    request_id: str

    prompt_tokens: list[int]

    max_new_tokens: int

    stream: bool

    max_buffer: int = 64

    timeout_seconds: float = 180.0

    submitted_at: float = field(
        default_factory=time.perf_counter
    )

    cancel_event: threading.Event = field(
        default_factory=threading.Event
    )

    result: Future = field(
        default_factory=Future
    )

    tokens: queue.Queue = field(init=False)

    _notification_lock: threading.Lock = field(
        default_factory=threading.Lock, init=False, repr=False, compare=False
    )
    _stream_loop: asyncio.AbstractEventLoop | None = field(
        default=None, init=False, repr=False, compare=False
    )
    _stream_event: asyncio.Event | None = field(
        default=None, init=False, repr=False, compare=False
    )

    def __post_init__(self):
        self.tokens = NotifyingTokenQueue(
            maxsize=self.max_buffer, notify=self._notify_stream
        )
        if self.stream:
            self.result.add_done_callback(self._notify_stream)

    def _notify_stream(self, _future=None):
        # Called from the worker (or the thread resolving the future).
        with self._notification_lock:
            loop = self._stream_loop
            event = self._stream_event
        if loop is not None and event is not None:
            try:
                loop.call_soon_threadsafe(event.set)
            except RuntimeError:
                if not loop.is_closed():
                    raise

    def bind_stream(self):
        """Register the single consumer on its own event loop."""
        loop = asyncio.get_running_loop()
        with self._notification_lock:
            if self._stream_event is not None:
                raise RuntimeError("Stream consumer already bound")
            self._stream_loop = loop
            self._stream_event = asyncio.Event()

    def unbind_stream(self):
        with self._notification_lock:
            self._stream_loop = None
            self._stream_event = None

    def publish_token(self, token_id):
        # Preserve queue.Full for the existing slow-consumer policy.
        self.tokens.put_nowait(token_id)

    async def wait_for_stream_activity(self, timeout):
        """Wait for a token or terminal state; False means keep-alive timeout."""
        event = self._stream_event
        if event is None:
            raise RuntimeError("Stream consumer not bound")
        # Clear BEFORE checking state, so publication racing with this
        # check cannot cause a lost wakeup. Queue contents remain authoritative.
        event.clear()
        if not self.tokens.empty() or self.result.done():
            return True
        try:
            await asyncio.wait_for(event.wait(), timeout=timeout)
            return True
        except asyncio.TimeoutError:
            return False

    @property
    def expired(self):

        return (
            time.perf_counter() - self.submitted_at
            >= self.timeout_seconds
        )

    def cancel(self):

        self.cancel_event.set()