"""Engine in a separate process must behave like the in-process worker."""
import json
import os
import threading
import time

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from isocline_infer.server.app import create_app  # noqa: E402
from isocline_infer.server.config import ServerConfig  # noqa: E402
from isocline_infer.server.engine_process import EngineProcessWorker  # noqa: E402
from tests.engine_process_fakes import (  # noqa: E402
    CRASH_AFTER, DECODE_MS, FakeGpuWorker, fake_engine, make_tokenizer)


@pytest.fixture(autouse=True)
def restore_process_state():
    """The in-process fake changes environment flags and stubs CUDA sync."""
    import torch
    environment, synchronize = dict(os.environ), torch.cuda.synchronize
    yield
    os.environ.clear()
    os.environ.update(environment)
    torch.cuda.synchronize = synchronize


@pytest.fixture(scope="module")
def tokenizer_path(tmp_path_factory):
    path = tmp_path_factory.mktemp("tok")
    make_tokenizer(path)
    return str(path)


def client(path, separate, **config):
    cfg = ServerConfig(model_path=path, model_name="m", **{"num_blocks": 256, **config})
    factory = (lambda c: EngineProcessWorker(c, fake_engine, (c,))) if separate else FakeGpuWorker
    return TestClient(create_app(cfg, worker_factory=factory))


def body(text, n, stream=False):
    out = dict(model="m", prompt=text, max_tokens=n, temperature=0, stream=stream)
    return dict(out, stream_options={"include_usage": True}) if stream else out


def events(response):
    return [json.loads(line[6:]) for line in response.text.split("\n")
            if line.startswith("data: {")]


def idle_metrics(c):
    for _ in range(100):
        m = c.get("/metrics").json()
        if m["outstanding_requests"] == 0 and m["scheduler"]["running"] == 0:
            return m
        time.sleep(.05)
    raise AssertionError(m)


def outputs(c):
    prompts = [("hello there " * k, 5 + 9 * k) for k in range(1, 9)]
    out = [None] * len(prompts)

    def one(i):
        text, n = prompts[i]
        if i % 2:
            r = c.post("/v1/completions", json=body(text, n, True))
            chunks = events(r)
            assert chunks[-1]["usage"]["completion_tokens"] == n
            out[i] = "".join(x["choices"][0]["text"] for x in chunks[:-1])
        else:
            r = c.post("/v1/completions", json=body(text, n)).json()
            assert r["usage"]["completion_tokens"] == n
            out[i] = r["choices"][0]["text"]

    threads = [threading.Thread(target=one, args=(i,)) for i in range(len(prompts))]
    [t.start() for t in threads]
    [t.join(30) for t in threads]
    return out, sum(n for _, n in prompts)


def test_same_output_and_counters_as_in_process(tokenizer_path, monkeypatch):
    results = []
    for separate, overlapped in ((False, "0"), (True, "0"), (False, "1"), (True, "1")):
        monkeypatch.setenv("ISOCLINE_INFER_OVERLAP", overlapped)
        with client(tokenizer_path, separate) as c:
            text, total = outputs(c)
            assert all(text)
            m = idle_metrics(c)
            assert m["ready"] and m["completed"] == 8 and m["generated_tokens"] == total
            assert m["scheduler"]["generated_tokens"] == total
            assert m["scheduler"]["kv"]["active_requests"] == 0
            assert "idle_coalesce" in m
            results.append(text)
    assert all(r == results[0] for r in results)


@pytest.mark.parametrize("overlapped", ("0", "1"))
def test_validation_overload_and_cancel(tokenizer_path, monkeypatch, overlapped):
    monkeypatch.setenv("ISOCLINE_INFER_OVERLAP", overlapped)
    monkeypatch.setenv(DECODE_MS, "20")
    with client(tokenizer_path, True, max_pending_requests=2, max_prompt_tokens=50) as c:
        assert c.post("/v1/completions", json=body("x" * 60, 4)).status_code == 400
        ids = [[], []]

        def long(i):
            with c.stream("POST", "/v1/completions", json=body("abc", 400, True)) as r:
                ids[i] = [r.headers["X-Request-ID"], None]
                ids[i][1] = r.read().decode()

        threads = [threading.Thread(target=long, args=(i,)) for i in range(2)]
        [t.start() for t in threads]
        for _ in range(100):
            if c.get("/metrics").json()["scheduler"]["running"] == 2:
                break
            time.sleep(.05)
        assert c.post("/v1/completions", json=body("abc", 4)).status_code == 429
        accepted = c.get("/metrics").json()
        assert accepted["accepted"] == 2 and accepted["rejected"] == 1
        # TestClient buffers whole streams, so take the ids from the worker.
        for request_id in list(c.app.state.worker.live):
            assert c.delete(f"/v1/requests/{request_id}").status_code == 200
        [t.join(10) for t in threads]
        assert all("cancelled" in text for _, text in ids)
        m = idle_metrics(c)
        assert m["cancelled"] == 2 and m["scheduler"]["kv"]["active_requests"] == 0
        assert c.post("/v1/completions", json=body("abc", 4)).status_code == 200


@pytest.mark.parametrize("overlapped", ("0", "1"))
def test_engine_failure_reaches_clients(tokenizer_path, monkeypatch, overlapped):
    monkeypatch.setenv("ISOCLINE_INFER_OVERLAP", overlapped)
    monkeypatch.setenv(CRASH_AFTER, "5")
    with client(tokenizer_path, True) as c:
        assert c.post("/v1/completions", json=body("abc", 50)).status_code == 503
        assert c.get("/health").status_code == 503
        assert c.post("/v1/completions", json=body("abc", 5)).status_code == 503


def test_killed_engine_fails_requests(tokenizer_path, monkeypatch):
    monkeypatch.setenv(DECODE_MS, "20")
    with client(tokenizer_path, True) as c:
        threading.Timer(.5, lambda: c.app.state.worker.process.kill()).start()
        assert c.post("/v1/completions", json=body("abc", 400)).status_code == 503
        assert c.get("/health").status_code == 503


def test_startup_failure_is_reported(tokenizer_path, monkeypatch):
    monkeypatch.setenv(CRASH_AFTER, "startup")
    with pytest.raises(RuntimeError, match="fake startup failure"):
        with client(tokenizer_path, True):
            pass


def test_launch_flags():
    from benchmarks.run_linux_high_concurrency_http import geometry, launch_command
    g = geometry(256, 128, 128)
    assert "--engine-process" in launch_command("isocline_complete", "m", 1, g, engine_process=True)
    assert "--engine-process" not in launch_command("isocline_complete", "m", 1, g)
