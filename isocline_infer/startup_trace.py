"""Opt-in, flush-on-write startup breadcrumbs. No CUDA calls or synchronization."""
import json
import os
import time

START = time.monotonic()
ENV = "ISOCLINE_INFER_STARTUP_TRACE"


def startup_event(stage, **fields):
    if os.environ.get(ENV) != "1":
        return
    print("ISOCLINE_STARTUP " + json.dumps({
        "stage": stage, "elapsed_s": round(time.monotonic() - START, 3),
        **fields,
    }, ensure_ascii=True, allow_nan=False), flush=True)
