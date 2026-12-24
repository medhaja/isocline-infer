"""Record every CUDA graph and compile every kernel before serving starts.

Otherwise the first batch of each size and length pauses users mid-reply, and
an unlucky mix of early requests decides which shapes get a graph at all.
"""
import math
import os
import time
from dataclasses import replace

from isocline_infer.engine.request import InferenceRequest
from isocline_infer.models.block_table_decode import COVERAGE_ROWS, RAGGED_BUCKETS

FLAG = "ISOCLINE_INFER_WARMUP"


def enabled():
    value = os.environ.get(FLAG, "0")
    if value not in ("0", "1"):
        raise ValueError(f"{FLAG} must be 0 or 1")
    return value == "1"


def plan(config, num_blocks, block_size):
    """(rows, prompt length, output tokens) groups covering each graph shape."""
    groups = []
    for width in RAGGED_BUCKETS:
        # Just over half the bucket, so that padding stays within its limit. The
        # extra 8 keep a prompt's last chunk from being a single token, which
        # the registry would record as a shape of its own.
        prompt = width // 2 + 8
        for rows in COVERAGE_ROWS:
            if rows > config.max_running_requests:
                continue
            # Decoding rows are scheduled first; prompts share what is left.
            room = max(1, config.max_batched_tokens - rows)
            steps = math.ceil(rows * prompt / room) + math.ceil(prompt / config.prefill_chunk_size) + 1
            output = steps + 3
            blocks = rows * (math.ceil((prompt + output) / block_size) + 1)
            if prompt + output <= width and blocks <= num_blocks:
                groups.append((rows, prompt, output))
    return groups


def run(executor, tokenizer, config, scheduler_class):
    """Uses a private scheduler, so serving statistics start at zero."""
    started = time.perf_counter()
    config = replace(config, enable_prefix_cache=False)
    groups = plan(config, executor.cache.num_blocks, executor.cache.block_size)
    for rows, prompt, output in groups:
        scheduler = scheduler_class(executor, tokenizer, config)
        for i in range(rows):
            scheduler.submit(InferenceRequest(
                f"warmup-{rows}-{prompt}-{i}", [100 + (i * 7 + j) % 5000 for j in range(prompt)],
                max_new_tokens=output, ignore_eos=True))
        scheduler.run_until_complete()
    graphs = executor.decode_graphs
    refused = len(graphs.registry_misses) if graphs else 0
    print(f"[Isocline Infer] Warmup: {len(graphs.entries) if graphs else 0} CUDA graphs, "
          + (f"{refused} shapes did not fit and will be slow, " if refused else "") +
          f"{time.perf_counter() - started:.1f} s", flush=True)
    return groups
