"""Startup must record every graph that serving can ask for, and no others."""
from types import SimpleNamespace

import pytest

from graph_fakes import fast_executor
from isocline_infer.engine import warmup
from isocline_infer.engine.scheduler import ContinuousBatchingScheduler
from isocline_infer.engine.scheduler_config import SchedulerConfig
from isocline_infer.models.block_table_decode import ANY_LENGTHS_FLAG, COVERAGE_ROWS, RAGGED_BUCKETS
from run_isocline_infer_v2 import FAST_CONFIG, FAST_ENVIRONMENT


@pytest.mark.parametrize("any_lengths", ("0", "1"))
@pytest.mark.parametrize("overlapped", ("0", "1"))
@pytest.mark.parametrize("blocks,widths", ((FAST_CONFIG["num_blocks"], RAGGED_BUCKETS), (256 * 17, (64, 128, 256))))
def test_every_graph_is_recorded_before_serving(monkeypatch, capsys, any_lengths, overlapped, blocks, widths):
    executor = fast_executor(monkeypatch, overlapped=overlapped, blocks=blocks)
    monkeypatch.setenv(ANY_LENGTHS_FLAG, any_lengths)
    config = SchedulerConfig(max_running_requests=256, max_batched_tokens=2048, prefill_chunk_size=128)
    free = executor.cache.allocator.num_free
    warmup.run(executor, SimpleNamespace(stop_token_ids=set()), config, ContinuousBatchingScheduler)
    stats = executor.decode_graphs.stats()
    needed = {f"{rows}x{width}:greedy:dynamic:block" for rows in COVERAGE_ROWS for width in widths}
    assert needed <= set(stats["keys"])
    if widths == RAGGED_BUCKETS:
        # Any other key would push a needed one out of the registry.
        assert needed == set(stats["keys"]) and not stats["registry_misses_by_key"]
        assert len(needed) == int(FAST_ENVIRONMENT["ISOCLINE_INFER_MAX_DECODE_GRAPHS"])
        assert "36 CUDA graphs" in capsys.readouterr().out
    # Nothing left behind for the first real request.
    assert not executor.cache.requests and executor.cache.allocator.num_free == free
    assert not executor.prefix.entries


def test_shapes_that_do_not_fit_are_reported(monkeypatch, capsys):
    executor = fast_executor(monkeypatch)
    executor.decode_graphs.max_graphs = 30
    config = SchedulerConfig(max_running_requests=256, max_batched_tokens=2048, prefill_chunk_size=128)
    warmup.run(executor, SimpleNamespace(stop_token_ids=set()), config, ContinuousBatchingScheduler)
    assert "30 CUDA graphs, 6 shapes did not fit" in capsys.readouterr().out


def test_flag(monkeypatch):
    monkeypatch.setenv(warmup.FLAG, "2")
    with pytest.raises(ValueError):
        warmup.enabled()
