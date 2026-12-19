"""Host-only validation and aggregation for the V3-M1 baseline."""
import math
import re
import statistics


def parse_case(text):
    match = re.fullmatch(r"([1-9]\d*)x([1-9]\d*)", text)
    if not match:
        raise ValueError("Case must be BATCHxPROMPT_TOKENS, e.g. 4x384")
    return tuple(map(int, match.groups()))


def prefill_ranges(length, chunk):
    """Avoid single-token prefill chunks so they cannot trigger decode graphs."""
    if length < 2 or chunk < 2:
        raise ValueError("Prefill needs at least two tokens per chunk")
    ranges = []
    start = 0
    while start < length:
        n = min(chunk, length - start)
        if length - start - n == 1:
            n -= 1
        if n < 2:
            raise ValueError("Cannot split prompt into chunks of at least two tokens")
        ranges.append((start, start + n))
        start += n
    return ranges


def validate_case(batch, prompt, steps, config, graph_limit):
    if not 1 <= batch <= config["max_running_requests"]:
        raise ValueError("Batch exceeds validated profile admission cap")
    if not 2 <= prompt <= config["max_prompt_tokens"]:
        raise ValueError("Prompt outside validated profile bounds")
    if not 1 <= steps < config["max_output_tokens"]:
        raise ValueError("Decode steps plus initial prefill token exceed output cap")
    if prompt + steps > graph_limit:
        raise ValueError("Context exceeds selected graph limit")
    bs = config["block_size"]
    required = batch * ((prompt + steps + bs - 1) // bs)
    if required > config["num_blocks"]:
        raise ValueError("Case exceeds KV block budget")
    chunk = min(config["prefill_chunk_size"], config["max_batched_tokens"] // batch)
    return prefill_ranges(prompt, chunk)


def summarize(values):
    values = sorted(float(x) for x in values)
    if not values or any(not math.isfinite(x) or x < 0 for x in values):
        raise ValueError("Expected nonempty finite nonnegative samples")
    return dict(median=statistics.median(values), minimum=values[0],
                maximum=values[-1], p95_nearest_rank=values[math.ceil(.95*len(values))-1])


def interval_union(intervals):
    """Union (not sum) of possibly overlapping kernel event intervals."""
    total = 0.0
    end = None
    for left, right in sorted(intervals):
        if right < left:
            raise ValueError("Invalid interval")
        if end is None or left >= end:
            total += right-left
            end = right
        elif right > end:
            total += right-end
            end = right
    return total


def kernel_summary(trace, limit=20):
    """Summarize complete Kineto kernel events in microseconds, not HW utilization."""
    grouped = {}
    intervals = []
    for event in trace.get("traceEvents", []):
        if not isinstance(event, dict) or event.get("ph") != "X" or str(event.get("cat", "")).lower() != "kernel":
            continue
        try:
            start, duration = float(event["ts"]), float(event["dur"])
        except (TypeError, ValueError, KeyError):
            continue
        end = start + duration
        if not all(map(math.isfinite, (start, duration, end))) or duration <= 0:
            continue
        name = str(event.get("name", "<unnamed>"))
        row = grouped.setdefault(name, dict(name=name, calls=0, duration_us=0.0))
        row["calls"] += 1
        row["duration_us"] += duration
        intervals.append((start, end))
    kernel_sum = sum(r["duration_us"] for r in grouped.values())
    union = interval_union(intervals)
    span = max((b for _, b in intervals), default=0)-min((a for a, _ in intervals), default=0)
    return dict(kernel_count=len(intervals), distinct_names=len(grouped),
                summed_kernel_us=kernel_sum, kernel_interval_union_us=union,
                kernel_window_us=span,
                kernel_window_coverage_pct=100*union/span if span else None,
                top_kernels=sorted(grouped.values(), key=lambda r:(-r["duration_us"], r["name"]))[:limit])


def compare_modes(eager, graph):
    """Only qualify speedup when both modes passed and token digests matched."""
    if not eager.get("valid") or not graph.get("valid"):
        return dict(qualified=False, reason="invalid_timing_or_repeat_parity")
    if eager["token_digest"] != graph["token_digest"]:
        return dict(qualified=False, reason="eager_graph_token_mismatch")
    if min(eager["decode_wall_ms"]["median"], graph["decode_wall_ms"]["median"],
           eager["prefill_wall_ms"]["median"], graph["prefill_wall_ms"]["median"])<=0:
        return dict(qualified=False, reason="nonpositive_median")
    return dict(qualified=True, decode_speedup=eager["decode_wall_ms"]["median"] /
                graph["decode_wall_ms"]["median"],
                prefill_speedup=eager["prefill_wall_ms"]["median"] /
                graph["prefill_wall_ms"]["median"])
