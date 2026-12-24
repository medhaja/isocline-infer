"""The real scheduler, batch builder and graph registry, without a GPU."""
from types import SimpleNamespace

import torch

from isocline_infer.config import ModelConfig
from isocline_infer.engine import batched_graph, overlap
from isocline_infer.engine.batch_executor import BatchedModelExecutor
from run_isocline_infer_v2 import FAST_CONFIG, FAST_ENVIRONMENT


class CountingModel(torch.nn.Module):
    """Counts requests whose attention would run one at a time."""

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1, dtype=torch.float16))
        self.config = ModelConfig(hidden_size=8, num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1)
        self.one_at_a_time = self.no_graph_decodes = 0

    def forward_batch(self, batch, cache, **_):
        if batch.num_tokens == len(batch.segments):
            self.no_graph_decodes += 1
        else:
            prompts, decodes = batch.mixed_prefill_metadata, batch.mixed_block_decode_metadata
            self.one_at_a_time += (len(batch.segments) - (prompts.descriptors.shape[0] if prompts else 0)
                                   - (decodes.table.shape[0] if decodes else 0))
        return torch.zeros(batch.last_indices.numel(), 4)


def capture(registry, entry):
    entry.graph = SimpleNamespace(replay=lambda: None)
    entry.logits = torch.zeros(entry.batch.last_indices.numel(), dtype=torch.long)
    registry.captures += 1


def fast_executor(monkeypatch, *, overlapped="0", blocks=FAST_CONFIG["num_blocks"]):
    for key, value in {**FAST_ENVIRONMENT, overlap.FLAG: overlapped, "ISOCLINE_INFER_GRAPH_GREEDY": "1",
                       "ISOCLINE_INFER_VECTORIZED_DECODE": "1", "ISOCLINE_INFER_REUSE_GRAPH_METADATA": "1"}.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (8, 6))
    registry = batched_graph.BatchedDecodeGraphs
    monkeypatch.setattr(registry, "_memory_stats", lambda self: {})
    monkeypatch.setattr(registry, "_capture", capture)
    executor = BatchedModelExecutor(CountingModel(), num_blocks=blocks, block_size=16)
    for name in ("packed_batch_metadata", "compact_decode_metadata", "block_table_decode", "mixed_block_decode"):
        setattr(executor, name, True)
    executor.decode_graphs = registry(executor.model, executor.cache, "cuda")
    assert executor.decode_graphs.dynamic_block_graph
    return executor
