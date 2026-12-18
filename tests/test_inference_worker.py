import threading
import time

import pytest

from isocline_infer.server.config import ServerConfig

from isocline_infer.server.protocol import (
    RequestHandle,
    InferenceError
)

from isocline_infer.server.worker import InferenceWorker


@pytest.fixture(scope="module")
def worker():

    w = InferenceWorker(
        ServerConfig(
            num_blocks=128,
            max_pending_requests=2,
            max_running_requests=2,
            max_stream_buffer=2,
            enable_prefix_cache=False
        )
    )

    w.start()

    try:

        w.ready.result(timeout=120)

        yield w

    finally:

        w.shutdown()


def make_handle(
    name,
    stream=False,
    count=16,
    buffer=2,
    timeout=60
):

    return RequestHandle(
        request_id=name,
        prompt_tokens=[1, 2, 3, 4],
        max_new_tokens=count,
        stream=stream,
        max_buffer=buffer,
        timeout_seconds=timeout
    )


def wait_idle(worker, timeout=10):

    deadline = time.monotonic() + timeout

    while time.monotonic() < deadline:

        stats = worker.stats()

        if (
            stats["outstanding_requests"] == 0
            and stats["scheduler"].get("running") == 0
            and stats["scheduler"].get("waiting") == 0
            and stats["scheduler"]["kv"][
                "active_requests"
            ] == 0
        ):

            return

        time.sleep(0.01)

    pytest.fail("Worker did not become idle")


def test_nonstreaming(worker):

    handle = make_handle(
        "normal",
        count=8
    )

    worker.submit(handle)

    result = handle.result.result(
        timeout=30
    )

    assert 1 <= len(result.token_ids) <= 8

    assert result.finish_reason in {
        "stop", "length"
    }

    wait_idle(worker)


def test_cancel(worker):

    handle = make_handle(
        "cancel",
        count=128
    )

    handle.cancel()

    worker.submit(handle)

    with pytest.raises(InferenceError) as exc:

        handle.result.result(timeout=30)

    assert exc.value.code == "cancelled"

    wait_idle(worker)


def test_expired_request(worker):

    handle = make_handle(
        "expired",
        timeout=0
    )

    worker.submit(handle)

    with pytest.raises(InferenceError) as exc:

        handle.result.result(timeout=30)

    assert exc.value.code == "timeout"

    wait_idle(worker)


def test_overload_and_running_cancellation(worker):

    # Test-only hook: install while worker is idle.
    wait_idle(worker)

    entered = threading.Event()

    proceed = threading.Event()

    original_step = worker.scheduler.step

    def gated_step():

        entered.set()

        if not proceed.wait(timeout=20):

            raise RuntimeError(
                "Test gate timed out"
            )

        return original_step()

    worker.scheduler.step = gated_step

    a = make_handle("overload-a", count=64)

    b = make_handle("overload-b", count=64)

    c = make_handle("overload-c", count=64)

    try:

        worker.submit(a)

        assert entered.wait(timeout=10)

        worker.submit(b)

        with pytest.raises(InferenceError) as exc:

            worker.submit(c)

        assert exc.value.code == "overloaded"

        assert worker.cancel(a.request_id)

        assert worker.cancel(b.request_id)

    finally:

        a.cancel()
        b.cancel()

        proceed.set()

        worker.scheduler.step = original_step

    for handle in [a, b]:

        with pytest.raises(InferenceError) as exc:

            handle.result.result(timeout=30)

        assert exc.value.code == "cancelled"

    wait_idle(worker)


def test_slow_consumer(worker):

    handle = make_handle(
        "slow-client",
        stream=True,
        count=128,
        buffer=1
    )

    worker.submit(handle)

    # Deliberately do not drain the stream queue.
    with pytest.raises(InferenceError) as exc:

        handle.result.result(timeout=30)

    assert exc.value.code == "slow_consumer"

    wait_idle(worker)


def test_worker_recovers_after_slow_consumer(worker):

    handle = make_handle(
        "healthy-client",
        count=8
    )

    worker.submit(handle)

    result = handle.result.result(timeout=30)

    assert len(result.token_ids) > 0

    wait_idle(worker)


def test_invalid_context(worker):

    handle = RequestHandle(
        request_id="oversized",
        prompt_tokens=[1] * 4097,
        max_new_tokens=8,
        stream=False
    )

    with pytest.raises(InferenceError) as exc:

        worker.submit(handle)

    assert exc.value.code == "invalid_request"