"""Opt-in bounded vectorization for eager decode batches rejected by the old cap.

Keep each attention gather within the existing 65,536 padded-token budget.
The chunks are contiguous in request order; no scheduler state or KV lifetime
is changed. No new numerical kernel is introduced.
"""
from collections import Counter
from dataclasses import dataclass

FLAG = "ISOCLINE_INFER_CHUNKED_DECODE"
CAP = 65536
_CALLS = Counter()


@dataclass(frozen=True)
class DecodeChunks:
    # Each entry: (start row, end row, flat physical slots, validity mask).
    entries: tuple


def ranges(lengths, cap=CAP):
    """Greedily partition in order; enforce both original gather guards."""
    if cap <= 0 or not lengths or any(n <= 0 or n > cap for n in lengths):
        return None
    result = []
    start = width = total = 0
    for i, n in enumerate(lengths):
        new_width = max(width, n)
        padded = (i-start+1)*new_width
        if i > start and (padded > cap or padded > 2*(total+n)):
            result.append((start, i))
            start, width, total = i, 0, 0
        width = max(width, n)
        total += n
    result.append((start, len(lengths)))
    return tuple(result)


def reset_stats():
    _CALLS.clear()


def record(entries, rows):
    _CALLS[f"{rows}:{len(entries)}"] += 1


def stats():
    return {"host_builds": sum(_CALLS.values()), "calls_by_shape": dict(_CALLS)}
