"""Opt-in timing of every engine step, written as JSON lines.

Diagnostic only. Records what the engine thread waits for, so slow waves can
be attributed to the GPU, to scheduling, or to the time between steps.
"""
import gc
import json
import os
import time

FLAG = "ISOCLINE_INFER_STEP_TRACE"
FLUSH_STEPS = 64


class StepTrace:

    def __init__(self, path):
        self.file = open(path, "w", encoding="utf-8")
        self.rows = []
        self.previous_end = None
        self.gc_ms = 0.
        self.gc_start = None
        gc.callbacks.append(self._on_gc)
        self.compiles = 0
        try:
            from triton.runtime.jit import JITFunction
            JITFunction.compiled_hook = self._on_compile
        except ImportError:
            pass

    def _on_compile(self, *args, **kwargs):
        self.compiles += 1

    def _on_gc(self, phase, info):
        now = time.perf_counter()
        if phase == "start":
            self.gc_start = now
        elif self.gc_start is not None:
            self.gc_ms += (now - self.gc_start) * 1000

    def record(self, start, end, profile, events, idle):
        """`start` and `end` bracket one scheduler step."""
        gap = 0. if self.previous_end is None else (start - self.previous_end) * 1000
        gpu = profile["forward_host_ms"] + profile["sync_wait_ms"]
        self.rows.append(dict(
            t=round(start, 6), step_ms=round((end - start) * 1000, 3), gap_ms=round(gap, 3),
            launch_ms=round(profile["forward_host_ms"], 3), wait_ms=round(profile["sync_wait_ms"], 3),
            host_ms=round((end - start) * 1000 - gpu, 3), gc_ms=round(self.gc_ms, 3),
            compiles=self.compiles,
            rows=profile["requests"], tokens=profile["tokens"], events=events))
        self.gc_ms = 0.
        self.compiles = 0
        # Waiting for new requests is not a gap.
        self.previous_end = None if idle else end
        if idle or len(self.rows) >= FLUSH_STEPS:
            self.file.write("".join(json.dumps(r) + "\n" for r in self.rows))
            self.file.flush()
            self.rows.clear()


def from_env():
    path = os.environ.get(FLAG, "")
    return StepTrace(path) if path else None
