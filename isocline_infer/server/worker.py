
import queue
import threading
import time
import logging
import os

from concurrent.futures import Future

import torch

from isocline_infer.models.weight_loader import load_model
from isocline_infer.startup_trace import startup_event
from isocline_infer.models.tokenizer import Tokenizer

from isocline_infer.engine.batch_executor import (
    BatchedModelExecutor
)
from isocline_infer.kernels.preload import preload_cuda_extensions
from isocline_infer.engine import warmup
from isocline_infer.engine.scheduler import (
    ContinuousBatchingScheduler
)

from isocline_infer.engine.scheduler_config import (
    SchedulerConfig
)

from isocline_infer.engine.request import InferenceRequest

from isocline_infer.server.config import ServerConfig
from isocline_infer.server import idle_coalesce, step_trace
from isocline_infer.models import fp16_accumulation, int8_gate_up

from isocline_infer.server.protocol import (
    RequestHandle,
    InferenceResult,
    InferenceError
)


DEBUG_LOGGING = os.environ.get("ISOCLINE_INFER_DEBUG", "0") == "1"

logger = logging.getLogger("isocline_infer.worker")

SNAPSHOT_INTERVAL_SECONDS = 0.1


class InferenceWorker:

    def __init__(self, config=None):

        self.config = config or ServerConfig()

        self.incoming = queue.Queue(
            maxsize=self.config.max_pending_requests
        )

        self.live = {}

        self.lock = threading.Lock()

        self.stop_event = threading.Event()

        self.ready = Future()

        self.thread = None

        self.tokenizer = None

        self.model = None

        self.executor = None

        self.scheduler = None

        self.fatal_error = None

        self.counters = {
            "accepted": 0,
            "completed": 0,
            "cancelled": 0,
            "failed": 0,
            "rejected": 0,
            "generated_tokens": 0
        }

        self.scheduler_snapshot = {}
        self.idle_coalesce_ms = idle_coalesce.parse_ms(os.environ.get(idle_coalesce.FLAG, "0"))
        self.idle_coalesce_stats = idle_coalesce.new_stats(self.idle_coalesce_ms)

    def start(self):

        if self.thread is not None:
            raise RuntimeError(
                "Worker already started"
            )

        self.thread = threading.Thread(
            target=self._run,
            name="isocline-infer-inference-worker",
            daemon=True
        )

        self.thread.start()

    def shutdown(self):

        with self.lock:

            self.stop_event.set()

            for handle in self.live.values():

                handle.cancel()

        if self.thread is not None:

            self.thread.join()

    def _initialize(self):

        if not torch.cuda.is_available():

            raise RuntimeError(
                "CUDA is not available"
            )

        # Explicitly select the CUDA device
        # in the inference worker thread.

        torch.cuda.set_device(0)

        print(
            "\n========== INFERENCE WORKER ==========",
            flush=True
        )

        print(
            "Thread:",
            threading.current_thread().name,
            flush=True
        )

        print(
            "PyTorch version:",
            torch.__version__,
            flush=True
        )

        print(
            "CUDA version:",
            torch.version.cuda,
            flush=True
        )

        print(
            "GPU:",
            torch.cuda.get_device_name(0),
            flush=True
        )

        print(
            "Intra-op threads:",
            torch.get_num_threads(),
            flush=True
        )

        print(
            "Inter-op threads:",
            torch.get_num_interop_threads(),
            flush=True
        )

        print(
            "Prefix caching:",
            self.config.enable_prefix_cache,
            flush=True
        )

        print(
            "Request timeout:",
            self.config.request_timeout_seconds,
            flush=True
        )

        print(
            "Maximum running requests:",
            self.config.max_running_requests,
            flush=True
        )

        startup_event("worker.load_model.begin")
        self.model = load_model(
            self.config.model_path
        )

        startup_event("worker.load_model.end")
        self.model.eval()
        startup_event("worker.preload.begin")
        preload_cuda_extensions()
        startup_event("worker.preload.end")

        # Calibrate and quantize with ordinary FP16 arithmetic, then switch
        # the remaining projections. Both precede CUDA Graph capture.
        if int8_gate_up.enabled():
            int8_gate_up.install(self.model, self.config.model_path)

        fp16_accumulation.install(self.model, fp16_accumulation.from_env())

        startup_event("worker.tokenizer.begin")
        self.tokenizer = Tokenizer(
            self.config.model_path
        )

        startup_event("worker.tokenizer.end")
        startup_event("worker.executor.begin")
        self.executor = BatchedModelExecutor(
            self.model,
            num_blocks=self.config.num_blocks,
            block_size=self.config.block_size
        )

        startup_event("worker.executor.end")
        startup_event("worker.scheduler.begin")
        self.scheduler = ContinuousBatchingScheduler(
            self.executor,
            self.tokenizer,
            SchedulerConfig(
                max_running_requests=(
                    self.config.max_running_requests
                ),
                max_batched_tokens=(
                    self.config.max_batched_tokens
                ),
                prefill_chunk_size=(
                    self.config.prefill_chunk_size
                ),
                enable_prefix_cache=(
                    self.config.enable_prefix_cache
                ),
                enable_preemption=True
            )
        )

        if warmup.enabled():
            warmup.run(
                self.executor,
                self.tokenizer,
                self.scheduler.config,
                ContinuousBatchingScheduler
            )

        startup_event("worker.scheduler.end")
        startup_event("worker.synchronize.begin")
        torch.cuda.synchronize()
        startup_event("worker.ready")

        print(
            "Inference worker initialized successfully.",
            flush=True
        )

        print(
            "======================================\n",
            flush=True
        )

    def validate_request(self, handle):

        prompt_length = len(
            handle.prompt_tokens
        )

        if prompt_length == 0:

            raise InferenceError(
                "Empty prompt",
                "invalid_request"
            )

        if (
            prompt_length
            > self.config.max_prompt_tokens
        ):

            raise InferenceError(
                "Prompt exceeds server limit",
                "invalid_request"
            )

        if not 1 <= handle.max_new_tokens <= (
            self.config.max_output_tokens
        ):

            raise InferenceError(
                "Invalid output token limit",
                "invalid_request"
            )

        if 0 < self.config.max_total_tokens < (
            prompt_length + handle.max_new_tokens
        ):

            raise InferenceError(
                "Prompt and output together exceed the limit of "
                f"{self.config.max_total_tokens} tokens",
                "invalid_request"
            )

        required = (
            prompt_length
            + handle.max_new_tokens
            - 1
        )

        capacity = min(
            self.model.config.max_position_embeddings,
            self.config.num_blocks
            * self.config.block_size
        )

        if required > capacity:

            raise InferenceError(
                "Request exceeds context capacity",
                "invalid_request"
            )

        if any(
            t < 0
            or t >= self.model.config.vocab_size
            for t in handle.prompt_tokens
        ):

            raise InferenceError(
                "Invalid token ID",
                "invalid_request"
            )

    def submit(self, handle: RequestHandle):

        with self.lock:

            if (
                self.stop_event.is_set()
                or self.fatal_error is not None
                or not self.ready.done()
            ):

                raise InferenceError(
                    "Worker unavailable",
                    "unavailable"
                )

            self.validate_request(handle)

            if len(self.live) >= (
                self.config.max_pending_requests
            ):

                self.counters["rejected"] += 1

                raise InferenceError(
                    "Inference queue is full",
                    "overloaded"
                )

            if handle.request_id in self.live:

                raise InferenceError(
                    "Duplicate request ID",
                    "invalid_request"
                )

            self.live[handle.request_id] = handle

            try:

                self.incoming.put_nowait(
                    handle
                )

            except queue.Full:

                del self.live[
                    handle.request_id
                ]

                self.counters["rejected"] += 1

                raise InferenceError(
                    "Inference queue is full",
                    "overloaded"
                )

            self.counters["accepted"] += 1

    def cancel(self, request_id):

        with self.lock:

            handle = self.live.get(
                request_id
            )

            if handle is None:

                return False

            handle.cancel()

            return True

    def _finish(
        self,
        handle,
        result=None,
        error=None
    ):

        with self.lock:

            removed = self.live.pop(
                handle.request_id,
                None
            )

            if removed is None:

                return

            if error is not None:

                if error.code in {
                    "cancelled",
                    "timeout",
                    "slow_consumer"
                }:

                    self.counters["cancelled"] += 1

                else:

                    self.counters["failed"] += 1

            else:

                self.counters["completed"] += 1

        # Resolve the future outside the lock.

        if not handle.result.done():

            if error is not None:

                handle.result.set_exception(
                    error
                )

            else:

                handle.result.set_result(
                    result
                )

        if error is not None:

            print(
                f"REQUEST FAILED | "
                f"ID={handle.request_id[-8:]} | "
                f"Code={error.code} | "
                f"Error={error}",
                flush=True
            )

        else:

            if DEBUG_LOGGING:
                print(
                    f"REQUEST COMPLETE | "
                    f"ID={handle.request_id[-8:]} | "
                    f"Tokens={len(result.token_ids)}",
                    flush=True
                )

    def _abort_reason(self, handle):

        if handle.cancel_event.is_set():

            return InferenceError(
                "Request cancelled",
                "cancelled"
            )

        if handle.expired:

            return InferenceError(
                "Request deadline exceeded",
                "timeout"
            )

        return None

    def _remove_scheduler_request(
        self,
        request_id
    ):

        self.scheduler.finished.pop(
            request_id,
            None
        )

        self.scheduler.requests.pop(
            request_id,
            None
        )

    def _admit(self, handle, active):

        error = self._abort_reason(
            handle
        )

        if error is not None:

            self._finish(
                handle,
                error=error
            )

            return

        request = InferenceRequest(
            request_id=handle.request_id,
            prompt_tokens=handle.prompt_tokens,
            max_new_tokens=handle.max_new_tokens
        )

        try:

            self.scheduler.submit(
                request
            )

            request.arrival_time = (
                handle.submitted_at
            )

        except ValueError as exc:

            self._finish(
                handle,
                error=InferenceError(
                    str(exc),
                    "invalid_request"
                )
            )

            return

        active[handle.request_id] = handle

        if DEBUG_LOGGING:
            print(
                f"ADMITTED | "
                f"ID={handle.request_id[-8:]} | "
                f"Prompt={len(handle.prompt_tokens)} | "
                f"Output={handle.max_new_tokens} | "
                f"Stream={handle.stream} | "
                f"Active={len(active)}",
                flush=True
            )

    def _run(self):

        active = {}

        try:

            self._initialize()

            trace = step_trace.from_env()

            if trace is not None:

                # Collect the executor's phase timings without printing them.
                self.executor.profile = True

            self._update_snapshot()

            snapshot_at = time.perf_counter()

            self.ready.set_result(True)

            while True:

                # Wait for new work when idle.

                was_idle = not active
                if was_idle:

                    if (
                        self.stop_event.is_set()
                        and self.incoming.empty()
                    ):

                        break

                    try:

                        handle = self.incoming.get(
                            timeout=0.05
                        )

                        self._admit(
                            handle,
                            active
                        )

                    except queue.Empty:

                        continue

                # Drain newly submitted requests.

                for _ in range(
                    self.config.max_pending_requests
                ):

                    try:

                        handle = (
                            self.incoming.get_nowait()
                        )

                    except queue.Empty:

                        break

                    self._admit(
                        handle,
                        active
                    )

                # Only a cold admission wave can wait. Continuous decoding
                # and the default (0 ms) retain the existing behavior.
                coalesced = idle_coalesce.collect(
                    self.incoming, active, self._admit, self.stop_event,
                    was_idle=was_idle, ms=self.idle_coalesce_ms,
                    max_requests=self.config.max_running_requests,
                    max_tokens=self.config.max_batched_tokens,
                )
                if coalesced is not None:
                    with self.lock:
                        idle_coalesce.record(self.idle_coalesce_stats, coalesced)

                # Cancel expired or disconnected
                # requests before GPU execution.

                for request_id, handle in list(
                    active.items()
                ):

                    error = self._abort_reason(
                        handle
                    )

                    if error is not None:

                        self.scheduler.cancel(
                            request_id
                        )

                        self._remove_scheduler_request(
                            request_id
                        )

                        self._finish(
                            handle,
                            error=error
                        )

                        del active[request_id]

                if not active:

                    self._update_snapshot()

                    self._step_end()

                    continue

                # ==================================
                # GPU EXECUTION
                # ==================================

                step_start = time.perf_counter()

                if DEBUG_LOGGING:
                    print(
                        f"STEP START | "
                        f"Active={len(active)} | "
                        f"Running={len(self.scheduler.running)} | "
                        f"Waiting={len(self.scheduler.waiting)} | "
                        f"FreeBlocks="
                        f"{self.executor.cache.allocator.num_free}",
                        flush=True
                    )

                # No repeating faulthandler watchdog.
                # Only this thread owns the scheduler.

                events = self.scheduler.step()

                elapsed = (
                    time.perf_counter()
                    - step_start
                )

                if DEBUG_LOGGING:
                    print(
                        f"STEP END | "
                        f"Running={len(self.scheduler.running)} | "
                        f"Waiting={len(self.scheduler.waiting)} | "
                        f"Events={len(events)} | "
                        f"Elapsed={elapsed:.3f}s",
                        flush=True
                    )

                if elapsed > 2.0:

                    print(
                        f"SLOW STEP | "
                        f"Elapsed={elapsed:.3f}s",
                        flush=True
                    )

                if DEBUG_LOGGING:
                    for r in self.scheduler.running.values():

                        print(
                            f"REQUEST | "
                            f"ID={r.request_id[-8:]} | "
                            f"Computed={r.computed_length} | "
                            f"Pending={r.pending_tokens} | "
                            f"Generated={len(r.output_tokens)} | "
                            f"Target={r.max_new_tokens} | "
                            f"Preemptions={r.preemptions}",
                            flush=True
                        )

                with self.lock:

                    self.counters["generated_tokens"] += (
                        len(events)
                    )

                # ==================================
                # ROUTE GENERATED TOKENS
                # ==================================

                for request_id, token_id in events:

                    handle = active.get(
                        request_id
                    )

                    if handle is None:

                        continue

                    error = self._abort_reason(
                        handle
                    )

                    if error is None and handle.stream:

                        try:

                            handle.publish_token(token_id)

                            if DEBUG_LOGGING:
                                print(
                                    f"PRODUCED | "
                                    f"ID={request_id[-8:]} | "
                                    f"Token={token_id} | "
                                    f"Queue={handle.tokens.qsize()}",
                                    flush=True
                                )

                        except queue.Full:

                            error = InferenceError(
                                "Streaming consumer too slow",
                                "slow_consumer"
                            )

                    if error is not None:

                        self.scheduler.cancel(
                            request_id
                        )

                        self._remove_scheduler_request(
                            request_id
                        )

                        self._finish(
                            handle,
                            error=error
                        )

                        del active[request_id]

                # ==================================
                # RESOLVE COMPLETED REQUESTS
                # ==================================

                for request_id, request in list(
                    self.scheduler.finished.items()
                ):

                    handle = active.pop(
                        request_id,
                        None
                    )

                    if handle is None:

                        continue

                    result = InferenceResult(
                        request_id=request_id,
                        token_ids=(
                            request.output_tokens.copy()
                        ),
                        prompt_tokens=len(
                            request.prompt_tokens
                        ),
                        finish_reason=(
                            request.finish_reason
                        ),
                        metrics=request.metrics()
                    )

                    self._remove_scheduler_request(
                        request_id
                    )

                    self._finish(
                        handle,
                        result=result
                    )

                # Metrics walk every request and cached block. Refresh them at
                # most ten times a second while busy, and always when idle.
                now = time.perf_counter()

                if (
                    not active
                    or now - snapshot_at >= SNAPSHOT_INTERVAL_SECONDS
                ):

                    self._update_snapshot()

                    snapshot_at = now

                self._step_end()

                if trace is not None:

                    trace.record(
                        step_start,
                        step_start + elapsed,
                        self.executor.last_profile,
                        len(events),
                        idle=not active
                    )

            # Graceful shutdown.

            self.executor.clear_prefix_cache()

            self._update_snapshot()

            self._step_end()

            print(
                "Inference worker stopped.",
                flush=True
            )

        except Exception as exc:

            logger.exception(
                "Fatal inference worker failure"
            )

            with self.lock:

                self.fatal_error = repr(exc)

                handles = list(
                    self.live.values()
                )

            if not self.ready.done():

                self.ready.set_exception(
                    exc
                )

            for handle in handles:

                self._finish(
                    handle,
                    error=InferenceError(
                        "Inference worker failed",
                        "worker_failed"
                    )
                )

    def _step_end(self):
        """Hook for a worker that runs in its own process."""

    def _update_snapshot(self):

        snapshot = {
            **self.scheduler.stats(),

            "kv": self.executor.memory_stats(),

            "prefix": self.executor.prefix.stats()
        }

        with self.lock:

            self.scheduler_snapshot = snapshot

    def stats(self):

        with self.lock:

            return {
                **self.counters,

                "outstanding_requests": len(
                    self.live
                ),

                "ready": (
                    self.ready.done()
                    and self.ready.exception() is None
                    and self.fatal_error is None
                    and not self.stop_event.is_set()
                ),

                "fatal_error": self.fatal_error,

                "idle_coalesce": dict(self.idle_coalesce_stats),
                "scheduler": self.scheduler_snapshot
            }

