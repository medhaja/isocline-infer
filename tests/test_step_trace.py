import json

import pytest

from benchmarks.run_linux_step_trace import describe, role, show, split_waves


def step(t, rows, tokens, events, **ms):
    return dict(dict(t=t, step_ms=10., gap_ms=1., launch_ms=2., wait_ms=6., host_ms=2., gc_ms=0.),
                rows=rows, tokens=tokens, events=events, **ms)


def test_waves_split_by_token_count():
    steps = [step(i, 4, 4, 4) for i in range(18)]
    waves = split_waves(steps, 8, 28)
    assert [len(w) for w in waves] == [7, 7] and waves[0][0]["t"] == 2 and waves[1][0]["t"] == 11
    for bad in (steps[:-1], steps + [step(18, 1, 1, 1)], [step(0, 9, 9, 9)]):
        with pytest.raises(ValueError):
            split_waves(bad, 8, 28)


def test_description_separates_prompt_and_decode_steps(capsys):
    steps = [step(10., 4, 90, 2, wait_ms=50., compiles=2), step(10.5, 4, 4, 4), step(11., 4, 4, 4, gc_ms=3.)]
    samples = [dict(t=t, cpu_mhz=m, cpu_c=None, gpu_mhz=1500., reasons=r, cpu_s={("engine", "7"): s})
               for t, m, r, s in ((9., 9., 0, 0.), (10.2, 4000., 0x4, 1.), (10.8, 3000., 0x20, 1.3), (99., 9., 0, 9.))]
    d = describe(steps, samples)
    assert d["prefill"]["steps"] == 1 and d["prefill"]["wait_ms"] == 50
    assert d["decode"]["steps"] == 2 and d["decode"]["wait_ms"] == 6 and d["gc_ms"] == 3 and d["compiles"] == 2
    assert d["cpu_mhz"] == 3500 and d["cpu_c"] is None and d["power_cap"] == d["thermal"] == .5
    assert d["busy"]["engine"] == pytest.approx(.5)
    show([dict(mode="two", tps=5000., **d)])
    assert "engine=0.50" in capsys.readouterr().out


def test_process_roles():
    assert role("python -m benchmarks.run_linux_high_concurrency_http --serve-profile x") == "http"
    assert role("python -m benchmarks.run_linux_high_concurrency_http --engines x") == "client"
    assert role("python -c from multiprocessing.spawn import spawn_main") == "engine"
    assert role("python -c from multiprocessing.resource_tracker import main") is None


def test_trace_file(tmp_path):
    from isocline_infer.server.step_trace import StepTrace
    trace = StepTrace(tmp_path / "s.jsonl")
    profile = dict(forward_host_ms=2., sync_wait_ms=5., requests=3, tokens=3)
    trace.record(1., 1.01, profile, 3, idle=False)
    trace.record(1.012, 1.02, profile, 3, idle=True)
    trace.record(5., 5.01, profile, 3, idle=True)
    rows = [json.loads(x) for x in (tmp_path / "s.jsonl").read_text().splitlines()]
    assert [r["gap_ms"] for r in rows] == [0, 2, 0]
    assert rows[0]["host_ms"] == pytest.approx(3) and rows[0]["events"] == 3


def test_identical_reply_share():
    from benchmarks.run_linux_step_trace import same_replies
    run = lambda *h: dict(rows=[dict(text_sha256=x) for x in h])
    assert same_replies([run("a", "b"), run("c", "d")], [run("a", "x"), run("c", "d")]) == .75
    assert same_replies([dict(rows=[dict(error="x")])], [dict(rows=[dict(error="x")])]) == 0
