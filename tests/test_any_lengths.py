"""Mixed request lengths must stay on the fast path."""
from types import SimpleNamespace

import pytest
import torch

from benchmarks.run_linux_mixed_chat import chat_work, measure
from graph_fakes import fast_executor
from isocline_infer.engine import warmup
from isocline_infer.engine.packed_metadata import build_ragged_direct, plan_ragged_direct
from isocline_infer.engine.scheduler import ContinuousBatchingScheduler
from isocline_infer.engine.scheduler_config import SchedulerConfig
from isocline_infer.models.block_table_decode import (
    ANY_LENGTHS_FLAG, DYNAMIC_FLAG, RAGGED_FLAG, any_lengths, ragged_bucket)
from test_packed_batch_metadata_host import Cache, State


@pytest.fixture
def flags(monkeypatch):
    for name in (RAGGED_FLAG, DYNAMIC_FLAG, ANY_LENGTHS_FLAG):
        monkeypatch.setenv(name, "1")


def test_bucket(monkeypatch, flags):
    spread = [2] * 31 + [512]
    for coverage in (False, True):
        assert ragged_bucket(32, spread, 16, coverage=coverage) == 512
        assert ragged_bucket(3, [2, 40, 65], 16, coverage=coverage) == 128
        for rows, lengths, block in ((1, [513], 16), (1, [1], 16), (1, [200], 8), (257, [9] * 257, 16), (2, [9], 16)):
            assert ragged_bucket(rows, lengths, block, coverage=coverage) is None
    monkeypatch.setenv(ANY_LENGTHS_FLAG, "0")
    assert ragged_bucket(32, spread, 16) is None
    monkeypatch.setenv(ANY_LENGTHS_FLAG, "yes")
    with pytest.raises(ValueError):
        any_lengths()


def items_for(lengths, decode=True):
    first = [0]
    out = []
    for i, n in enumerate(lengths):
        blocks = (n + 15) // 16
        out.append(SimpleNamespace(state=State(str(i), n - 1, list(range(first[0], first[0] + blocks))),
                                   token_ids=[i + 1], is_decode=decode))
        first[0] += blocks
    return out


def test_last_token_of_a_chunked_prompt_is_a_decode_row(monkeypatch, flags):
    items = items_for([129, 30])
    items[0].is_decode = False
    assert plan_ragged_direct(Cache(), items) == plan_ragged_direct(Cache(), items_for([129, 30]))
    # A one-token prompt has no history yet, so it stays a prompt.
    assert plan_ragged_direct(Cache(), items_for([1, 30], decode=False)) is None
    monkeypatch.setenv(ANY_LENGTHS_FLAG, "0")
    assert plan_ragged_direct(Cache(), items) is None


@pytest.mark.parametrize("users", (3, 50, 256))
def test_mixed_chat_never_leaves_the_fast_path(monkeypatch, users):
    executor = fast_executor(monkeypatch, overlapped="1")
    config = SchedulerConfig(max_running_requests=256, max_batched_tokens=2048, prefill_chunk_size=128)
    warmup.run(executor, SimpleNamespace(stop_token_ids=set()), config, ContinuousBatchingScheduler)
    model, work = executor.model, chat_work(list(range(3000)), max(users, 24))
    # Prompts that leave a single token after a 128-token chunk.
    work[:3] = [(list(range(n)), 20) for n in (129, 257, 385)]
    _, before = measure(executor, work, users, False)
    assert model.one_at_a_time and model.no_graph_decodes
    model.one_at_a_time = model.no_graph_decodes = 0
    replies, after = measure(executor, work, users, True)
    assert [len(r) for r in replies] == [n for _, n in work]
    assert not model.one_at_a_time and not model.no_graph_decodes and not after["refused"]
    assert after["graph_steps"] > before["graph_steps"]


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability(0) != (8, 6),
                    reason="SM86 required")
def test_widely_different_lengths_match_separate_requests(flags):
    from isocline_infer.memory.paged_cache import PagedKVCache
    from isocline_infer.models.native_decode import decode_attention
    lengths = [2, 512, 17, 33, 300, 16, 65, 128]
    with torch.inference_mode():
        torch.manual_seed(3)
        cache = PagedKVCache(SimpleNamespace(num_hidden_layers=1, num_key_value_heads=2, head_dim=64),
                             num_blocks=256, block_size=16, device="cuda", dtype=torch.float16)
        cache.keys.normal_(0, .5)
        cache.values.normal_(0, .5)
        q = torch.randn(1, 14, len(lengths), 64, device="cuda", dtype=torch.float16)
        batch, _ = build_ragged_direct(Cache(), items_for(lengths), "cuda")
        assert batch.block_decode_metadata.table.shape == (len(lengths), 32)
        out = decode_attention(q, cache, 0, batch.block_decode_metadata)
        for i, segment in enumerate(batch.segments):
            k, v = (x[0].reshape(-1, 2, 64)[segment.read_slots].float().permute(1, 0, 2).repeat_interleave(7, 0)
                    for x in (cache.keys, cache.values))
            scores = (q[0, :, i:i + 1].float() @ k.transpose(1, 2)) / 8
            expected = scores.softmax(-1) @ v
            assert segment.read_slots.numel() == lengths[i]
            assert torch.allclose(out[0, :, i:i + 1].float(), expected, atol=5e-3), i
