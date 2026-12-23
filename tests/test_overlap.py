"""Overlapped steps must produce exactly what one-at-a-time steps produce."""
import random
from types import SimpleNamespace

import pytest
import torch

from isocline_infer.config import ModelConfig
from isocline_infer.engine import overlap
from isocline_infer.engine.batch_executor import BatchedModelExecutor
from isocline_infer.engine.request import InferenceRequest
from isocline_infer.engine.scheduler import ContinuousBatchingScheduler
from isocline_infer.engine.scheduler_config import SchedulerConfig

VOCAB = 97


class HistoryModel(torch.nn.Module):
    """Next token depends on the whole history, as stored in the KV blocks.

    Any wrong input token, block reuse or ordering mistake changes the output.
    """

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))
        self.config = ModelConfig(vocab_size=VOCAB, hidden_size=8, num_hidden_layers=1,
                                  num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=512)
        self.weights = torch.arange(3, 515).double()

    def forward_batch(self, batch, cache, **_):
        store = cache.keys[0].view(-1, 1, 4)
        store[batch.write_slots, 0, 0] = batch.input_ids[0].float()
        logits = torch.zeros(len(batch.segments), VOCAB)
        for i, s in enumerate(batch.segments):
            history = store[s.read_slots, 0, 0].double()
            logits[i, int((history * self.weights[:len(history)]).sum() * 31 + len(history)) % VOCAB] = 1
        return logits


class DelayedExecutor(BatchedModelExecutor):
    """Fails if the scheduler looks at tokens before reading the step."""

    unread = 0

    def queue_read(self, tokens):
        DelayedExecutor.unread += 1
        assert DelayedExecutor.unread <= 2, "more than one step queued ahead"
        return super().queue_read(tokens)

    def read_tokens(self, handle):
        DelayedExecutor.unread -= 1
        return super().read_tokens(handle)


def run(monkeypatch, overlapped, seed, *, blocks, prefix, cancel=False, stops=()):
    monkeypatch.setenv(overlap.FLAG, str(int(overlapped)))
    monkeypatch.setenv("ISOCLINE_INFER_GRAPH_GREEDY", "1")
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    DelayedExecutor.unread = 0
    rng = random.Random(seed)
    executor = DelayedExecutor(HistoryModel(), num_blocks=blocks, block_size=4)
    scheduler = ContinuousBatchingScheduler(
        executor, SimpleNamespace(stop_token_ids=set(stops)),
        SchedulerConfig(max_running_requests=6, max_batched_tokens=24, prefill_chunk_size=8,
                        enable_prefix_cache=prefix))
    assert scheduler.overlap == overlapped
    shared = [rng.randrange(VOCAB) for _ in range(12)]
    work = [(shared[:rng.choice((0, 5, 8, 12))] + [rng.randrange(VOCAB) for _ in range(rng.randrange(1, 14))],
             rng.randrange(1, 22), rng.randrange(0, 40)) for _ in range(20)]
    doomed = {i: rng.randrange(1, 30) for i in range(0, 20, 5)} if cancel else {}
    streamed, step = {}, 0
    while step <= 40 or scheduler.has_work:
        for i, (prompt, limit, arrival) in enumerate(work):
            if arrival == step:
                scheduler.submit(InferenceRequest(str(i), prompt, max_new_tokens=limit))
            if i in doomed and step == arrival + doomed[i]:
                scheduler.cancel(str(i))
        for request_id, token in scheduler.step():
            streamed.setdefault(request_id, []).append(token)
        # A step left with only discarded rows is dropped without being read.
        DelayedExecutor.unread = int(scheduler.queued is not None)
        step += 1
        assert step < 5000
        assert all(r.inflight in (0, 1) for r in scheduler.running.values())
    done = scheduler.finished
    assert set(done) == {str(i) for i in range(20)} and scheduler.queued is None
    assert all(r.inflight == 0 and r.state is None for r in done.values())
    assert all(streamed.get(k, []) == r.output_tokens for k, r in done.items())
    executor.clear_prefix_cache()
    executor.cache.allocator.check_invariants()
    assert executor.cache.allocator.num_free == blocks and not executor.cache.requests
    return ({k: (r.output_tokens, r.finish_reason) for k, r in done.items() if int(k) not in doomed},
            scheduler)


@pytest.mark.parametrize("prefix", (False, True))
@pytest.mark.parametrize("blocks", (200, 14))
@pytest.mark.parametrize("stops", ((), tuple(range(0, VOCAB, 9))))
def test_same_tokens_as_one_step_at_a_time(monkeypatch, prefix, blocks, stops):
    preempted = stopped = 0
    for seed in range(12):
        options = dict(blocks=blocks, prefix=prefix, stops=stops)
        expected, _ = run(monkeypatch, False, seed, **options)
        actual, scheduler = run(monkeypatch, True, seed, **options)
        assert actual == expected
        preempted += scheduler.total_preemptions
        stopped += sum(reason == "stop" for _, reason in actual.values())
    # The scenarios must really exercise the hard cases.
    assert (preempted > 0) == (blocks == 14)
    assert (stopped > 0) == bool(stops)


@pytest.mark.parametrize("blocks", (200, 14))
def test_cancelling_does_not_disturb_other_requests(monkeypatch, blocks):
    for seed in range(12):
        options = dict(blocks=blocks, prefix=True, cancel=True, stops=(5, 50))
        assert run(monkeypatch, True, seed, **options)[0] == run(monkeypatch, False, seed, **options)[0]


def test_requires_greedy_execution(monkeypatch):
    monkeypatch.setenv(overlap.FLAG, "1")
    with pytest.raises(ValueError):
        ContinuousBatchingScheduler(SimpleNamespace(graph_greedy=False), None)
    monkeypatch.setenv(overlap.FLAG, "maybe")
    with pytest.raises(ValueError):
        overlap.enabled()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_same_tokens_on_the_gpu(monkeypatch):
    from isocline_infer.models.qwen import QwenForCausalLM
    torch.manual_seed(11)
    model = QwenForCausalLM(ModelConfig(
        vocab_size=512, hidden_size=128, intermediate_size=256, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=2)).half().cuda().eval().requires_grad_(False)
    rng = random.Random(2)
    work = [([rng.randrange(512) for _ in range(rng.randrange(3, 60))], rng.randrange(5, 60)) for _ in range(12)]
    outputs = []
    for overlapped in (False, True, True):
        monkeypatch.setenv(overlap.FLAG, str(int(overlapped)))
        monkeypatch.setenv("ISOCLINE_INFER_GRAPH_GREEDY", "1")
        executor = BatchedModelExecutor(model, num_blocks=200, block_size=16)
        scheduler = ContinuousBatchingScheduler(
            executor, SimpleNamespace(stop_token_ids=set()),
            SchedulerConfig(max_running_requests=12, max_batched_tokens=2048, prefill_chunk_size=128,
                            enable_prefix_cache=False))
        for i, (prompt, limit) in enumerate(work):
            scheduler.submit(InferenceRequest(str(i), prompt, max_new_tokens=limit))
        done = scheduler.run_until_complete()
        outputs.append([done[str(i)].output_tokens for i in range(len(work))])
        assert [len(o) for o in outputs[-1]] == [n for _, n in work]
    # All requests start together, so both modes run identical batches.
    assert outputs[0] == outputs[1] == outputs[2]
