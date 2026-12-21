import pytest
import torch
from types import SimpleNamespace

from isocline_infer.config import ModelConfig
from isocline_infer.engine.batch import BatchItem
from isocline_infer.engine.batch_executor import BatchedModelExecutor
from isocline_infer.engine.batched_graph import BatchedDecodeGraphs
from isocline_infer.engine.request import InferenceRequest
from isocline_infer.engine.scheduler import ContinuousBatchingScheduler
from isocline_infer.engine.scheduler_config import SchedulerConfig
from isocline_infer.models.qwen import QwenForCausalLM


def test_greedy_graph_forward_contract_cpu():
    logits = torch.tensor([[1., 3., 3.], [5., 2., 1.]])
    model = SimpleNamespace(forward_batch=lambda *args, **kwargs: logits)
    graph = object.__new__(BatchedDecodeGraphs)
    graph.model = model
    graph.cache = None
    entry = SimpleNamespace(batch=None, slots=None, valid=None, greedy=False)
    assert graph._forward(entry) is logits
    entry.greedy = True
    assert graph._forward(entry).tolist() == [1, 0]
    assert graph._key_label((4, 64)) != graph._key_label((4, 64, True))


def test_graph_native_w8a8_scope_cpu():
    from isocline_infer.models.w8a8_decode_adaptive import capture_enabled
    logits = torch.tensor([[1., 3., 3.]])
    calls = []

    def forward(*args, **kwargs):
        calls.append(capture_enabled())
        return logits

    graph = object.__new__(BatchedDecodeGraphs)
    graph.model = SimpleNamespace(forward_batch=forward)
    graph.cache = None
    entry = SimpleNamespace(batch=None, slots=None, valid=None, greedy=True)
    assert graph._forward(entry).tolist() == [1]
    entry.native_w8a8 = True
    assert graph._forward(entry).tolist() == [1]
    entry.native_w8a8 = False
    assert graph._forward(entry).tolist() == [1]
    assert calls == [False, True, False]
    assert not capture_enabled()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@torch.inference_mode()
def test_graph_greedy_replay_and_logits_api(monkeypatch):
    for key, value in {'BATCHED_GRAPH':'1', 'PADDED_GRAPH':'1',
                       'VECTORIZED_DECODE':'1', 'MAX_DECODE_GRAPHS':'16',
                       'MAX_CONTEXT_PADDING_RATIO':'4', 'REUSE_GRAPH_METADATA':'0'}.items():
        monkeypatch.setenv('ISOCLINE_INFER_' + key, value)
    torch.manual_seed(42)
    config = ModelConfig(vocab_size=256, hidden_size=64, intermediate_size=128,
                         num_hidden_layers=2, num_attention_heads=4,
                         num_key_value_heads=2, max_position_embeddings=512)
    model = QwenForCausalLM(config).cuda().eval()
    ex = BatchedModelExecutor(model, num_blocks=128, block_size=4)
    saved = None
    expected_bytes = 0
    for cycle, count in enumerate([3, 4, 3]):
        a = [ex.create_request(f'a-{cycle}-{i}') for i in range(count)]
        b = [ex.create_request(f'b-{cycle}-{i}') for i in range(count)]
        prompts = [[1, 2, 3, 4+i] for i in range(count)]
        # Mixed/prefill fallback returns IDs in greedy mode and logits normally.
        eager_logits = ex.execute_batch([BatchItem(s, p) for s,p in zip(a,prompts)])
        eager_ids = ex.execute_batch([BatchItem(s, p) for s,p in zip(b,prompts)], greedy=True)
        assert eager_logits.shape == (count, 256)
        torch.testing.assert_close(eager_ids, eager_logits.argmax(-1), atol=0, rtol=0)
        for step in range(2):
            tokens = [20+i+step for i in range(count)]
            logits = ex.execute_batch([BatchItem(s,[t]) for s,t in zip(a,tokens)])
            ids = ex.execute_batch([BatchItem(s,[t]) for s,t in zip(b,tokens)], greedy=True)
            assert logits.shape == (count, 256)
            assert ids.shape == (count,) and ids.dtype == torch.long
            torch.testing.assert_close(ids, logits.argmax(-1), atol=0, rtol=0)
            expected_bytes += logits.numel()*logits.element_size() + ids.numel()*ids.element_size()
            if saved is None:
                saved = (ids, ids.clone())
            torch.testing.assert_close(*saved, atol=0, rtol=0)
        for state in a+b:
            ex.release_request(state)
    stats = ex.decode_graphs.stats()
    assert stats['captures'] == 2 and stats['greedy_replays'] == 6
    assert stats['greedy_rows'] == 20
    assert stats['cloned_output_bytes'] == expected_bytes
    assert ex.cache.allocator.num_free == 128
    ex.cache.allocator.check_invariants()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@torch.inference_mode()
def test_scheduler_greedy_parity(monkeypatch):
    monkeypatch.setenv('ISOCLINE_INFER_BATCHED_GRAPH','1')
    monkeypatch.setenv('ISOCLINE_INFER_PADDED_GRAPH','1')
    monkeypatch.setenv('ISOCLINE_INFER_MAX_DECODE_GRAPHS','16')
    torch.manual_seed(42)
    model = QwenForCausalLM(ModelConfig(vocab_size=256, hidden_size=64,
        intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=2, max_position_embeddings=512)).cuda().eval()
    outputs = []
    for mode in ('0','1'):
        monkeypatch.setenv('ISOCLINE_INFER_GRAPH_GREEDY',mode)
        ex = BatchedModelExecutor(model,num_blocks=128,block_size=4)
        scheduler = ContinuousBatchingScheduler(ex,SimpleNamespace(stop_token_ids=set()),
            SchedulerConfig(max_running_requests=4,max_batched_tokens=16,
                            prefill_chunk_size=3,enable_prefix_cache=False))
        reqs = [InferenceRequest(str(i),[1,2,3,4]+[9]*i,max_new_tokens=5+i,ignore_eos=True)
                for i in range(3)]
        for r in reqs: scheduler.submit(r)
        scheduler.run_until_complete()
        outputs.append([r.output_tokens for r in reqs])
        assert [len(r.output_tokens) for r in reqs] == [5,6,7]
        assert ex.cache.allocator.num_free == 128
        if mode=='1': assert ex.decode_graphs.greedy_replays > 0
    assert outputs[0] == outputs[1]
