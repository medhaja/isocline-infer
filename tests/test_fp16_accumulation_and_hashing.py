import asyncio
import json
import random
from unittest.mock import patch

import pytest
import torch

from isocline_infer.config import ModelConfig
from isocline_infer.memory.paged_cache import PagedKVCache
from isocline_infer.memory.prefix_cache import PrefixCache
from isocline_infer.models import fp16_accumulation as acc
from isocline_infer.models.qwen import QwenForCausalLM


def small_config():
    return ModelConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                       num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512)


def grow(prefix, state, tokens, n):
    prefix.cache.reserve(state, n)
    prefix.cache.commit(state, n)
    if prefix.needs_publish(state):
        prefix.publish(state, tokens[:state.length])


def test_incremental_publish_matches_full_rehash():
    rng = random.Random(3)
    for _ in range(30):
        prefix = PrefixCache(PagedKVCache(small_config(), num_blocks=64, block_size=4, device="cpu",
                                          dtype=torch.float32))
        shared = [rng.randrange(50) for _ in range(24)]
        for i in range(4):
            tokens = shared[:rng.randrange(1, 24)] + [rng.randrange(50) for _ in range(20)]
            state = prefix.cache.create_request(str(i))
            prefix.attach(state, tokens)
            while state.length < len(tokens):
                grow(prefix, state, tokens, min(rng.randrange(1, 7), len(tokens) - state.length))
            full = prefix.hasher.hash_prefix(tokens)
            assert state.block_hashes == full
            assert all(h in prefix.entries for h in full)
        prefix.allocator.check_invariants()


def test_decode_hashes_each_block_once():
    prefix = PrefixCache(PagedKVCache(small_config(), num_blocks=64, block_size=4, device="cpu",
                                      dtype=torch.float32))
    state = prefix.cache.create_request("a")
    tokens = list(range(50))
    with patch.object(prefix.hasher, "hash_block", wraps=prefix.hasher.hash_block) as h:
        for _ in range(48):
            grow(prefix, state, tokens, 1)
    assert h.call_count == 12


def test_rollback_drops_replaced_block_hashes():
    from isocline_infer.engine import speculative
    rollback = next(f for n, f in vars(speculative).items()
                    if callable(f) and (f.__doc__ or "").startswith("Rollback a completed"))
    prefix = PrefixCache(PagedKVCache(small_config(), num_blocks=64, block_size=4, device="cpu",
                                      dtype=torch.float32))
    state = prefix.cache.create_request("a")
    first = list(range(12))
    grow(prefix, state, first, 12)
    rollback(prefix.cache, state, 6)
    second = first[:6] + [40, 41, 42, 43, 44, 45]
    grow(prefix, state, second, 6)
    assert state.block_hashes == prefix.hasher.hash_prefix(second)


@pytest.mark.parametrize("mode,count", [("off", 0), ("gate_up", 4), ("attention", 12), ("head", 13), ("all", 15)])
def test_accumulation_scope(mode, count):
    model = QwenForCausalLM(small_config()).half()
    names = {m: n for n, m in model.named_modules()}
    seen = []
    original = torch.nn.functional.linear

    def linear(x, w, b=None):
        owner = next(n for m, n in names.items() if isinstance(m, torch.nn.Linear) and m.weight is w)
        seen.append((owner, torch.backends.cuda.matmul.allow_fp16_accumulation))
        return original(x, w, b)

    before = torch.backends.cuda.matmul.allow_fp16_accumulation
    ids = torch.arange(6)[None]
    with torch.inference_mode():
        expected = model(ids)
        with acc.scoped(model, mode), patch.object(torch.nn.functional, "linear", linear):
            out = model(ids)
        chosen = {n for n, _ in acc.selected(model, mode)}
        assert len(chosen) == count
        assert len(seen) == 15 and all(flag == (n in chosen) for n, flag in seen)
        assert torch.equal(out, expected) and torch.equal(model(ids), expected)
    assert torch.backends.cuda.matmul.allow_fp16_accumulation == before
    assert not any("forward" in vars(m) for m in model.modules())


def test_accumulation_rejects_bad_input(monkeypatch):
    model = QwenForCausalLM(small_config())
    with pytest.raises(ValueError):
        acc.install(model, "all")  # FP32 weights
    model.half()
    acc.install(model, "gate_up")
    with pytest.raises(ValueError):
        acc.install(model, "gate_up")
    monkeypatch.setenv(acc.FLAG, "everything")
    with pytest.raises(ValueError):
        acc.from_env()


def test_quality_summary():
    from benchmarks.run_linux_fp16_accumulation import compare_window, quality_verdict, summarize_windows
    g = torch.Generator().manual_seed(1)
    ref = torch.randn(40, 64, generator=g)
    y = torch.randint(64, (40,), generator=g)
    same = [compare_window(torch, ref, ref, y) for _ in range(4)]
    q = summarize_windows(same)
    assert q["nll_increase"] == q["mean_kl"] == 0 and q["top1_agreement"] == 1 and quality_verdict(q)
    noisy = summarize_windows([compare_window(torch, ref, ref + torch.randn(40, 64, generator=g), y) for _ in range(4)])
    assert noisy["mean_kl"] > .1 and not quality_verdict(noisy)
    bad = ref.clone(); bad[0, 0] = float("nan")
    assert not quality_verdict(summarize_windows(same + [compare_window(torch, ref, bad, y)]))


class ByteTokenizer:
    """Enough of the tokenizer interface for the streaming decoder."""

    def __init__(self):
        from tokenizers import Tokenizer, decoders, models, pre_tokenizers
        alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
        backend = Tokenizer(models.BPE(vocab={c: i for i, c in enumerate(alphabet)}, merges=[]))
        backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        backend.decoder = decoders.ByteLevel()
        self.backend_tokenizer = backend
        self.tokenizer = self

    def decode(self, ids, skip_special_tokens=True, clean_up_tokenization_spaces=False):
        return self.backend_tokenizer.decode(ids, skip_special_tokens=skip_special_tokens)


def stream(monkeypatch, flush_ms, text):
    app = pytest.importorskip("isocline_infer.server.app")
    from isocline_infer.server.protocol import InferenceResult, RequestHandle
    monkeypatch.setattr(app, "STREAM_FLUSH_MS", flush_ms)
    tok = ByteTokenizer()
    ids = tok.backend_tokenizer.encode(text).ids

    async def run():
        handle = RequestHandle("r", [1], len(ids), True, max_buffer=256)

        async def produce():
            for t in ids:
                handle.publish_token(t)
                await asyncio.sleep(.002)
            handle.result.set_result(InferenceResult("r", ids, 1, "length", {}))

        task = asyncio.create_task(produce())
        writes = [w async for w in app.stream_completion(handle, tok, 0, "m", True, True)]
        await task
        return writes

    return asyncio.run(run())


def test_grouped_streaming_sends_identical_events(monkeypatch):
    text = "Grouped writes keep every event. ಕನ್ನಡ 你好 😀 " * 2
    single, grouped = stream(monkeypatch, 0, text), stream(monkeypatch, 40, text)
    assert "".join(single) == "".join(grouped)
    assert len(grouped) < len(single) / 3
    body = "".join(json.loads(e[6:])["choices"][0]["delta"].get("content", "")
                   for e in "".join(grouped).split("\n\n")
                   if e.startswith("data: {") and '"choices": []' not in e)
    assert body == text


def test_flush_validation():
    app = pytest.importorskip("isocline_infer.server.app")
    for bad in ("-1", "201", "nan", "x"):
        with pytest.raises(ValueError):
            app.parse_stream_flush_ms(bad)


@pytest.mark.parametrize("mode,accumulated,int8", [
    ("reference", 0, False), ("all", 15, False), ("int8_gate", 0, True), ("int8_gate_all", 15, True)])
def test_benchmark_settings_combine_and_restore(mode, accumulated, int8):
    from types import SimpleNamespace
    from benchmarks.run_linux_fp16_accumulation import configured
    model = QwenForCausalLM(small_config()).half()
    calls = []

    def fake(mlp):
        def run(x, profile, rows, counter):
            assert profile == "gate" and rows == x.shape[1] == 128
            counter[0] += 1
            calls.append(mlp)
            return mlp.down_proj(torch.nn.functional.silu(mlp.gate_proj.weight @ x[0].T).T[None])
        return SimpleNamespace(mlp=mlp, run=run)

    prepared = [fake(layer.mlp) for layer in model.model.layers]
    ids = torch.zeros(1, 128, dtype=torch.long)
    with torch.inference_mode():
        expected = model(ids)
        with configured(model, mode, prepared, 128):
            model(ids)
            assert sum("_fp16_accumulation" in vars(m) for m in model.modules()) == accumulated
        assert len(calls) == (2 if int8 else 0)
        assert torch.equal(model(ids), expected)
    if int8:
        with pytest.raises(RuntimeError):
            with configured(model, mode, prepared, 128):
                pass
