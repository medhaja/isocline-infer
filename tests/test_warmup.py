"""Startup must cover every graph shape serving can ask for."""
import os
from types import SimpleNamespace

import pytest
import torch

from isocline_infer.config import ModelConfig
from isocline_infer.engine import overlap, warmup
from isocline_infer.engine.batch_executor import BatchedModelExecutor
from isocline_infer.engine.scheduler import ContinuousBatchingScheduler
from isocline_infer.engine.scheduler_config import SchedulerConfig
from isocline_infer.models.block_table_decode import COVERAGE_ROWS, RAGGED_BUCKETS, block_graph_key
from run_isocline_infer_v2 import FAST_CONFIG, FAST_ENVIRONMENT


class RecordingModel(torch.nn.Module):

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1, dtype=torch.float16))
        self.config = ModelConfig(hidden_size=8, num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1)
        self.shapes = set()

    def forward_batch(self, batch, cache, **_):
        if batch.block_decode_metadata is not None:
            self.shapes.add(block_graph_key(batch, dynamic=True))
        return torch.zeros(batch.last_indices.numel(), 4)


@pytest.mark.parametrize("overlapped", ("0", "1"))
@pytest.mark.parametrize("blocks,widths", ((FAST_CONFIG["num_blocks"], RAGGED_BUCKETS), (256 * 17, (64, 128, 256))))
def test_every_shape_is_recorded_before_serving(monkeypatch, overlapped, blocks, widths):
    for key, value in FAST_ENVIRONMENT.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv(overlap.FLAG, overlapped)
    monkeypatch.setenv("ISOCLINE_INFER_GRAPH_GREEDY", "1")
    monkeypatch.setenv("ISOCLINE_INFER_VECTORIZED_DECODE", "1")
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    executor = BatchedModelExecutor(RecordingModel(), num_blocks=blocks, block_size=16)
    for name in ("packed_batch_metadata", "compact_decode_metadata", "block_table_decode", "mixed_block_decode"):
        setattr(executor, name, True)
    config = SchedulerConfig(max_running_requests=256, max_batched_tokens=2048, prefill_chunk_size=128)
    warmup.run(executor, SimpleNamespace(stop_token_ids=set()), config, ContinuousBatchingScheduler)
    needed = {(rows, width) for rows in COVERAGE_ROWS for width in widths}
    assert needed <= executor.model.shapes
    if widths == RAGGED_BUCKETS:
        assert executor.model.shapes == needed
        assert len(needed) <= int(FAST_ENVIRONMENT["ISOCLINE_INFER_MAX_DECODE_GRAPHS"])
    # Nothing left behind for the first real request.
    assert not executor.cache.requests and executor.cache.allocator.num_free == blocks
    assert not executor.prefix.entries


def test_flag(monkeypatch):
    monkeypatch.setenv(warmup.FLAG, "2")
    with pytest.raises(ValueError):
        warmup.enabled()
