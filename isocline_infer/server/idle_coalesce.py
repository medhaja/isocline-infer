"""Bounded, opt-in admission coalescing for an otherwise idle worker.

No waiting during active inference. The initial nonblocking drain remains
unchanged. The caller exclusively owns the active request dictionary.
"""
import math
import queue
import time

FLAG = "ISOCLINE_INFER_IDLE_COALESCE_MS"
MAX_MS = 20.0


def parse_ms(value):
    try:
        ms = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{FLAG} must be a number in [0, {MAX_MS}]") from exc
    if not math.isfinite(ms) or not 0 <= ms <= MAX_MS:
        raise ValueError(f"{FLAG} must be in [0, {MAX_MS}]")
    return ms


def new_stats(ms):
    return dict(configured_ms=ms, windows=0, waited_ms=0.0,
                initial_requests=0, additional_requests=0, full_windows=0,
                first_batch_requests=0)


def record(stats, result):
    if result is None:
        return
    stats["windows"] += 1
    stats["waited_ms"] += result["waited_ms"]
    stats["initial_requests"] += result["initial"]
    stats["additional_requests"] += result["additional"]
    stats["full_windows"] += int(result["full"])
    stats["first_batch_requests"] += result["initial"] + result["additional"]


def collect(incoming, active, admit, stop, *, was_idle, ms, max_requests,
            max_tokens, clock=time.perf_counter):
    """Wait at most ms from the start of the extra collection window.

    Return counters for idle waves, including the zero-delay control. An already filled token
    or request budget is never delayed. Cancelled/rejected admissions do
    not count toward the batch. Shutdown is bounded by the same deadline.
    """
    if not was_idle or not active:
        return None

    initial = len(active)
    tokens = sum(len(r.prompt_tokens) for r in active.values())
    start = clock()
    deadline = start + ms / 1000.
    waited = 0.0

    while (ms > 0 and max_requests > 1 and len(active) < max_requests
           and tokens < max_tokens and not stop.is_set()):
        remaining = deadline - clock()
        if remaining <= 0:
            break
        # Avoid waiting for an already expired or cancelled request.
        if any(r.cancel_event.is_set() or r.expired for r in active.values()):
            break
        before = clock()
        try:
            handle = incoming.get(timeout=remaining)
        except queue.Empty:
            waited += max(0., clock() - before)
            break
        waited += max(0., clock() - before)
        n = len(active)
        admit(handle, active)
        if len(active) > n:
            tokens += len(handle.prompt_tokens)

    return dict(initial=initial, additional=len(active)-initial,
                waited_ms=waited*1000.,
                full=len(active)>=max_requests or tokens>=max_tokens)
