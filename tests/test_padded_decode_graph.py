import pytest
import torch

from isocline_infer.config import ModelConfig
from isocline_infer.engine.batch import BatchItem, BatchSegment, PackedBatch
from isocline_infer.engine.batched_graph import graph_key, prepare_padded_batch
from isocline_infer.engine.batch_executor import BatchedModelExecutor
from isocline_infer.memory.paged_cache import PagedKVCache
from isocline_infer.models.qwen import QwenForCausalLM


def tiny_config():
    return ModelConfig(vocab_size=256, hidden_size=64, intermediate_size=128,
                       num_hidden_layers=2, num_attention_heads=4,
                       num_key_value_heads=2, max_position_embeddings=512)


def test_padded_metadata_and_scratch_cpu():
    cache = PagedKVCache(tiny_config(), num_blocks=16, block_size=4, device='cpu')
    scratch = cache.reserve_graph_scratch(32)
    assert scratch.tolist() == list(range(64, 96))
    assert cache.allocator.num_free == 16
    assert cache.keys.shape[1] == 24
    segments = [BatchSegment(str(i), i, i+1, 2, torch.tensor([3*i, 3*i+1, 3*i+2]))
                for i in range(3)]
    batch = PackedBatch(torch.tensor([[1, 2, 3]]), torch.tensor([2, 2, 2]),
                        torch.tensor([2, 5, 8]), torch.arange(3), segments)
    assert graph_key(batch) is None
    assert graph_key(batch, padded=True) == (4, 64)
    fixed, slots, mask = prepare_padded_batch(batch, 4, 64, scratch)
    assert fixed.input_ids.tolist() == [[1, 2, 3, 0]]
    assert fixed.write_slots.tolist() == [2, 5, 8, 64]
    assert slots.reshape(4, 64)[-1].tolist() == [64] * 64
    assert mask.sum(1).tolist() == [3, 3, 3, 1]
    assert batch.num_tokens == 3
    assert batch.last_indices.tolist() == [0, 1, 2]
    segments[0].past_length = 0
    assert graph_key(batch, padded=True) is None
    with pytest.raises(ValueError):
        cache.reserve_graph_scratch(32)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@torch.inference_mode()
def test_padded_replay_and_scratch_isolation(monkeypatch):
    monkeypatch.setenv('ISOCLINE_INFER_BATCHED_GRAPH', '1')
    monkeypatch.setenv('ISOCLINE_INFER_PADDED_GRAPH', '1')
    monkeypatch.setenv('ISOCLINE_INFER_MAX_DECODE_GRAPHS', '16')
    monkeypatch.setenv('ISOCLINE_INFER_VECTORIZED_DECODE', '1')
    torch.manual_seed(42)
    model = QwenForCausalLM(tiny_config()).cuda().eval()
    ex = BatchedModelExecutor(model, num_blocks=128, block_size=4)
    blocker = ex.create_request('blocker')
    ex.execute_batch([BatchItem(blocker, [7, 8, 9, 10])])
    block = blocker.block_table[0]
    keys = ex.cache.keys[:, block].clone()
    values = ex.cache.values[:, block].clone()
    saved = None
    for r, count in enumerate([3, 4, 3]):
        states = [ex.create_request(f'{r}-{i}') for i in range(count)]
        histories = [[1, 2, 3, 4+i] + [9]*r for i in range(count)]
        ex.execute_batch([BatchItem(s, h) for s, h in zip(states, histories)])
        for step in range(2):
            tokens = [21+i+step for i in range(count)]
            logits = ex.execute_batch([BatchItem(s, [t]) for s,t in zip(states,tokens)])
            assert logits.shape == (count, 256)
            for i,t in enumerate(tokens):
                histories[i].append(t)
                expected = model(torch.tensor([histories[i]], device='cuda'), last_token_only=True)[0,-1]
                torch.testing.assert_close(logits[i], expected, atol=1e-4, rtol=1e-4)
                assert states[i].length == len(histories[i])
            torch.testing.assert_close(ex.cache.keys[:,block], keys, atol=0, rtol=0)
            torch.testing.assert_close(ex.cache.values[:,block], values, atol=0, rtol=0)
            if saved is None:
                saved = (logits, logits.clone())
            torch.testing.assert_close(*saved, atol=0, rtol=0)
        for state in states:
            ex.release_request(state)
    ex.release_request(blocker)
    g = ex.decode_graphs
    assert g.captures == 1 and g.replays == 6 and g.padded_replays == 4
    assert g.real_rows == 20 and g.padding_rows == 4
    assert ex.cache.allocator.num_free == 128
    ex.cache.allocator.check_invariants()
