import pytest
import torch

from isocline_infer.config import ModelConfig
from isocline_infer.engine.batch import BatchItem, BatchSegment, PackedBatch
from isocline_infer.engine.batch_executor import BatchedModelExecutor
from isocline_infer.engine.batched_graph import graph_key, prepare_slots
from isocline_infer.models.qwen import QwenForCausalLM


def test_graph_metadata_cpu():
    segments = [BatchSegment('a', 0, 1, 2, torch.tensor([7, 2, 5])),
                BatchSegment('b', 1, 2, 3, torch.tensor([9, 3, 6, 1]))]
    batch = PackedBatch(torch.tensor([[1, 2]]), torch.tensor([2, 3]),
                        torch.tensor([5, 1]), torch.arange(2), segments)
    assert graph_key(batch) == (2, 64)
    slots, valid = prepare_slots(batch, 64)
    assert slots.reshape(2, 64)[0, :5].tolist() == [7, 2, 5, 7, 7]
    assert valid.sum(dim=1).tolist() == [3, 4]
    segments[0].past_length = 0
    assert graph_key(batch) is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@torch.inference_mode()
def test_graph_replay_changes_requests_and_slots(monkeypatch):
    monkeypatch.setenv('ISOCLINE_INFER_BATCHED_GRAPH', '1')
    monkeypatch.setenv('ISOCLINE_INFER_VECTORIZED_DECODE', '1')
    torch.manual_seed(42)
    config = ModelConfig(vocab_size=256, hidden_size=64, intermediate_size=128,
                         num_hidden_layers=2, num_attention_heads=4,
                         num_key_value_heads=2, max_position_embeddings=512)
    model = QwenForCausalLM(config).cuda().eval()
    ex = BatchedModelExecutor(model, num_blocks=128, block_size=4)
    saved = None
    for round_idx in range(2):
        # Change physical mappings, token values and lengths between captures.
        blocker = ex.create_request(f'blocker{round_idx}')
        if round_idx:
            ex.execute_batch([BatchItem(blocker, [7] * 9)])
        states = [ex.create_request(f'{round_idx}-{i}') for i in range(2)]
        histories = [[1, 2, 3, 4] + [9] * round_idx, [11, 12, 13, 14, 15, 16]]
        ex.execute_batch([BatchItem(s, h) for s, h in zip(states, histories)])
        for step in range(3):
            tokens = [21 + step + round_idx, 31 + step]
            logits = ex.execute_batch([BatchItem(s, [t]) for s, t in zip(states, tokens)])
            for i, t in enumerate(tokens):
                histories[i].append(t)
                expected = model(torch.tensor([histories[i]], device='cuda'), last_token_only=True)[0, -1]
                torch.testing.assert_close(logits[i], expected, atol=1e-4, rtol=1e-4)
            if saved is None:
                saved = (logits, logits.clone())
            torch.testing.assert_close(*saved, atol=0, rtol=0)
        for state in states + [blocker]:
            ex.release_request(state)
    assert ex.decode_graphs.captures == 1
    assert ex.decode_graphs.replays == 6
    assert ex.cache.allocator.num_free == 128
