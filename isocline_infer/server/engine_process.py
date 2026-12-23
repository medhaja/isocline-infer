"""Run the inference worker in its own process, away from HTTP streaming.

In one process, SSE streaming for hundreds of clients competes with the
scheduler for the GIL, leaving the GPU idle between steps. Here the parent
keeps HTTP, tokenization and detokenization; the child owns CUDA, the model
and the scheduler. One message per engine step carries every new token.
"""
import asyncio
import multiprocessing
import queue
import signal
import threading
from types import SimpleNamespace

from isocline_infer.models.tokenizer import Tokenizer
from isocline_infer.server.protocol import InferenceError, RequestHandle
from isocline_infer.server.worker import InferenceWorker

SHUTDOWN_SECONDS = 60


class _RemoteHandle(RequestHandle):
    """Child-side request: tokens join the step's outgoing message."""

    outbox = None

    def publish_token(self, token_id):
        self.outbox.append((self.request_id, token_id))


def attach(worker, send):
    """Send tokens, results and metrics of `worker` once per loop iteration."""
    tokens, finished = [], []
    finish, snapshot = worker._finish, worker._update_snapshot
    pending = {}

    def on_finish(handle, result=None, error=None):
        finish(handle, result=result, error=error)
        finished.append((handle.request_id, result,
                         None if error is None else (str(error), error.code)))

    def on_snapshot():
        snapshot()
        pending["scheduler"] = worker.scheduler_snapshot
        pending["idle_coalesce"] = dict(worker.idle_coalesce_stats)

    def on_step_end():
        if tokens or finished or pending:
            # Covers non-streamed requests, whose tokens are not relayed.
            pending["generated_tokens"] = worker.counters["generated_tokens"]
            send(("step", list(tokens), list(finished), dict(pending)))
            tokens.clear()
            finished.clear()
            pending.clear()

    worker._finish = on_finish
    worker._update_snapshot = on_snapshot
    worker._step_end = on_step_end
    return tokens


def run_engine(worker, connection):
    """Child main loop: relay requests to the worker until the parent leaves."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    lock = threading.Lock()

    def send(message):
        with lock:
            try:
                connection.send(message)
            except (BrokenPipeError, OSError):
                worker.stop_event.set()

    outbox = attach(worker, send)
    worker.start()
    try:
        worker.ready.result()
    except Exception as exc:
        send(("failed", repr(exc)))
        return
    cfg = worker.model.config
    send(("ready", dict(vocab_size=cfg.vocab_size,
                        max_position_embeddings=cfg.max_position_embeddings),
          worker.scheduler_snapshot))
    # The worker thread may die on a fatal error; tell the parent when it does.
    threading.Thread(target=lambda: (worker.thread.join(),
                                     send(("stopped", worker.fatal_error))),
                     daemon=True).start()
    while True:
        try:
            kind, value = connection.recv()
        except (EOFError, OSError):
            break
        if kind == "submit":
            handle = _RemoteHandle(**value)
            handle.outbox = outbox
            try:
                worker.submit(handle)
            except InferenceError as exc:
                send(("step", [], [(handle.request_id, None, (str(exc), exc.code))], {}))
        elif kind == "cancel":
            worker.cancel(value)
        elif kind == "shutdown":
            break
    worker.shutdown()


class _Outgoing:
    """Stands in for the worker's request queue; forwards to the child."""

    def __init__(self, send):
        self.send = send

    def put_nowait(self, handle):
        self.send(("submit", dict(
            request_id=handle.request_id, prompt_tokens=handle.prompt_tokens,
            max_new_tokens=handle.max_new_tokens, stream=handle.stream,
            max_buffer=handle.max_buffer, timeout_seconds=handle.timeout_seconds,
            # perf_counter is system-wide, so queue times stay correct.
            submitted_at=handle.submitted_at)))


class EngineProcessWorker(InferenceWorker):
    """Same interface as InferenceWorker, for use inside the HTTP process."""

    def __init__(self, config, target, args=()):
        super().__init__(config)
        self.target, self.args = target, args
        self.incoming = _Outgoing(self._send)
        self.send_lock = threading.Lock()
        self.remote_idle_coalesce = None

    def _send(self, message):
        with self.send_lock:
            try:
                self.connection.send(message)
            except (BrokenPipeError, OSError) as exc:
                raise InferenceError("Worker unavailable", "unavailable") from exc

    def start(self):
        if self.thread is not None:
            raise RuntimeError("Worker already started")
        self.loop = asyncio.get_running_loop()
        context = multiprocessing.get_context("spawn")
        self.connection, child = context.Pipe()
        self.process = context.Process(target=self.target, args=(*self.args, child),
                                       name="isocline-engine", daemon=True)
        self.process.start()
        child.close()
        self.tokenizer = Tokenizer(self.config.model_path)
        self.thread = threading.Thread(target=self._receive, name="isocline-engine-reader", daemon=True)
        self.thread.start()

    def _receive(self):
        while True:
            try:
                message = self.connection.recv()
            except (EOFError, OSError):
                message = ("stopped", None if self.stop_event.is_set() else "Engine process exited")
            try:
                self.loop.call_soon_threadsafe(self._handle, message)
            except RuntimeError:
                return  # The HTTP event loop has already closed.
            if message[0] in ("stopped", "failed"):
                return

    def _handle(self, message):
        """Runs on the HTTP event loop, once per engine step."""
        kind = message[0]
        if kind == "step":
            self._deliver(*message[1:])
        elif kind == "ready":
            self.model = SimpleNamespace(config=SimpleNamespace(**message[1]))
            self.scheduler_snapshot = message[2]
            self.ready.set_result(True)
        else:
            self._stopped(message[1])

    def _deliver(self, tokens, finished, update):
        for request_id, token_id in tokens:
            handle = self.live.get(request_id)
            if handle is None or not handle.stream:
                continue
            try:
                # Already on the consumer's loop: no per-token thread wakeup.
                queue.Queue.put(handle.tokens, token_id, block=False)
            except queue.Full:
                handle.cancel()
                self._finish(handle, error=InferenceError(
                    "Streaming consumer too slow", "slow_consumer"))
                continue
            if handle._stream_event is not None:
                handle._stream_event.set()
        for request_id, result, error in finished:
            handle = self.live.get(request_id)
            if handle is not None:
                self._finish(handle, result=result,
                             error=None if error is None else InferenceError(*error))
        if "generated_tokens" in update:
            self.counters["generated_tokens"] = update["generated_tokens"]
        if "scheduler" in update:
            self.scheduler_snapshot = update["scheduler"]
            self.remote_idle_coalesce = update["idle_coalesce"]

    def _stopped(self, error):
        if error is not None:
            self.fatal_error = error
        if not self.ready.done():
            self.ready.set_exception(RuntimeError(f"Engine failed to start: {error}"))
        for handle in list(self.live.values()):
            self._finish(handle, error=InferenceError("Inference worker failed", "worker_failed"))

    def submit(self, handle):
        cancel = handle.cancel

        def forward_cancel():
            if not handle.cancel_event.is_set():
                cancel()
                if handle.request_id in self.live:
                    try:
                        self._send(("cancel", handle.request_id))
                    except InferenceError:
                        pass  # A dead engine already fails its requests.

        handle.cancel = forward_cancel
        try:
            super().submit(handle)
        except InferenceError:
            if self.live.get(handle.request_id) is handle:
                del self.live[handle.request_id]
            raise

    def stats(self):
        stats = super().stats()
        if self.remote_idle_coalesce is not None:
            stats["idle_coalesce"] = self.remote_idle_coalesce
        return stats

    def shutdown(self):
        self.stop_event.set()
        try:
            self._send(("shutdown", None))
        except InferenceError:
            pass
        self.process.join(SHUTDOWN_SECONDS)
        if self.process.is_alive():
            self.process.terminate()
            self.process.join()
        self.thread.join(5)
        self.connection.close()
