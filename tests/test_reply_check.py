import pytest
import torch

from benchmarks.run_linux_reply_check import compare, generate, make_work, score
from isocline_infer.config import ModelConfig
from isocline_infer.engine import overlap
from isocline_infer.engine.batch_executor import BatchedModelExecutor
from isocline_infer.models.qwen import QwenForCausalLM


@pytest.fixture
def executor(monkeypatch):
    monkeypatch.setenv("ISOCLINE_INFER_GRAPH_GREEDY", "1")
    monkeypatch.setenv(overlap.FLAG, "0")
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    torch.manual_seed(5)
    model = QwenForCausalLM(ModelConfig(vocab_size=200, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                        num_attention_heads=4, num_key_value_heads=2)).eval().requires_grad_(False)
    return BatchedModelExecutor(model, num_blocks=200, block_size=16)


def test_correct_replies_score_perfectly_and_bugs_stand_out(executor):
    ids = [(i * 37 + i // 7) % 200 for i in range(400)]
    work = [(p[:20 + i], 6 + i) for i, (p, _) in enumerate(make_work(ids, 12, False))]
    with torch.inference_mode():
        normal, _ = generate(executor, work, False, rows=5, budget=64)
        overlapped, _ = generate(executor, work, True, rows=5, budget=64)
        assert normal == overlapped and [len(r) for r in normal] == [n for _, n in work]
        good = score(torch, executor.model, work, normal)
        # FP32 on a CPU: only reduction-order noise separates the two paths.
        assert good["tokens"] == sum(n for _, n in work)
        assert good["mean_shortfall"] < 1e-4 and good["clearly_worse"] == 0
        broken = [r[:3] + [(t + 1) % 200 for t in r[3:]] for r in normal]
        bad = score(torch, executor.model, work, broken)
        assert bad["mean_shortfall"] > 100 * good["mean_shortfall"] + .05 and bad["top_choice"] < good["top_choice"]


def test_compare():
    assert compare([[1, 2], [3, 4]], [[1, 2], [3, 5]]) == (.5, .75)


def test_work_is_distinct_and_checked():
    work = make_work(list(range(2000)), 256, True)
    assert len({tuple(p) for p, _ in work}) == 256 and all(len(p) == 128 for p, _ in work)
    with pytest.raises(ValueError):
        make_work(list(range(200)), 256, True)


def test_int8_can_be_removed():
    from isocline_infer.models import int8_gate_up
    model = QwenForCausalLM(ModelConfig(vocab_size=20, hidden_size=16, intermediate_size=16, num_hidden_layers=2,
                                        num_attention_heads=2, num_key_value_heads=1))
    model.model.layers[0].mlp.forward = lambda x: x
    int8_gate_up.remove(model)
    assert not any("forward" in vars(layer.mlp) for layer in model.model.layers)
