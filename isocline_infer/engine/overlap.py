"""Opt-in overlap of scheduling with GPU execution.

Normally the GPU sits idle while the CPU reads a step's tokens, reports them
and plans the next step. With overlap the next step is planned and queued
while the current one runs: its input tokens are copied on the GPU straight
from the running step's output, before the CPU has seen them.

Why this is safe:
- All GPU work, including the token copy, goes to one CUDA stream and runs in
  the order it was queued. KV blocks released by the CPU can be reused at once,
  because the reuse is queued behind every earlier read or write.
- How long a request may still run is known in advance, except for stop
  tokens. A request that turns out to have stopped has one extra row in the
  queued step; that row is discarded.
"""
import os

import torch

FLAG = "ISOCLINE_INFER_OVERLAP"


def enabled():
    value = os.environ.get(FLAG, "0")
    if value not in ("0", "1"):
        raise ValueError(f"{FLAG} must be 0 or 1")
    return value == "1"


def to_device(values, device):
    """Copy a list of integers without waiting for queued GPU work."""
    device = torch.device(device)
    if device.type != "cuda" or not enabled():
        return torch.tensor(values, device=device, dtype=torch.long)
    # The pinned buffer is kept until the copy has run (PyTorch tracks it).
    return torch.tensor(values, dtype=torch.long).pin_memory().to(device, non_blocking=True)


class RunningStep:
    """One queued step whose tokens have not been read yet."""

    def __init__(self, items, requests, tokens, handle, samples, profile):
        self.items, self.requests = items, requests
        self.tokens, self.handle = tokens, handle
        self.samples, self.profile = samples, profile
        self.row = {r.request_id: row for row, r in enumerate(requests)}
