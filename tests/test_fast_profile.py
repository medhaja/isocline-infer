import json
from types import SimpleNamespace

import pytest
import torch

from benchmarks.run_linux_high_concurrency_http import geometry, isocline_overrides
from isocline_infer.config import ModelConfig
from isocline_infer.memory.paged_cache import PagedKVCache
from isocline_infer.server.config import ServerConfig
from isocline_infer.server.protocol import InferenceError
from isocline_infer.server.worker import InferenceWorker
from run_isocline_infer_v2 import plan


@pytest.fixture
def model_path(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps(dict(
        model_type="qwen2", num_hidden_layers=24, hidden_size=896, num_attention_heads=14,
        num_key_value_heads=2, intermediate_size=4864, vocab_size=151936)))
    return tmp_path


def test_launcher_uses_exactly_the_measured_settings(model_path):
    measured = plan("small-fp16", model_path=model_path)["environment"]
    measured.update(isocline_overrides("isocline_complete", geometry(256, 128, 128)))
    measured.update(ISOCLINE_INFER_FP16_ACCUMULATION="all", ISOCLINE_INFER_STREAM_FLUSH_MS="50.0",
                    ISOCLINE_INFER_STEP_TRACE="", ISOCLINE_INFER_INT8_GATE_UP="1", ISOCLINE_INFER_OVERLAP="1",
                    ISOCLINE_INFER_BLOCK_GQA_LOOP="64x4")
    p = plan("small-fast", model_path=model_path)
    assert p["environment"] == measured and p["engine_process"]
    config = ServerConfig(**p["config"])
    # Every admitted request can reach its limit without preemption.
    assert config.num_blocks * 16 >= config.max_running_requests * (config.max_total_tokens + 16)
    assert not plan("small-fp16", model_path=model_path)["engine_process"]


def test_total_token_limit():
    worker = InferenceWorker(ServerConfig(max_total_tokens=512, max_prompt_tokens=448, max_output_tokens=448))
    worker.model = SimpleNamespace(config=ModelConfig())
    request = lambda prompt, output: SimpleNamespace(prompt_tokens=[1] * prompt, max_new_tokens=output)
    worker.validate_request(request(400, 112))
    with pytest.raises(InferenceError, match="limit of 512"):
        worker.validate_request(request(400, 113))
    worker.config = ServerConfig()
    worker.validate_request(request(400, 113))


def test_scratch_never_holds_two_pools(monkeypatch):
    cache = PagedKVCache(ModelConfig(hidden_size=32, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2),
                         num_blocks=8, block_size=4, device="cpu", dtype=torch.float32)
    empty = torch.empty

    def tracked(*args, **kwargs):
        assert cache.keys is None and cache.values is None
        return empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", tracked)
    slots = cache.reserve_graph_scratch(6)
    assert slots.tolist() == list(range(32, 38))
    assert cache.keys.shape == cache.values.shape == (2, 10, 4, 2, 8)
