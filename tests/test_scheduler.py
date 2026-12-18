import pytest
import torch

from isocline_infer.config import ModelConfig

from isocline_infer.models.qwen import QwenForCausalLM

from isocline_infer.engine.batch_executor import (
    BatchedModelExecutor
)

from isocline_infer.engine.request import InferenceRequest

from isocline_infer.engine.scheduler import (
    ContinuousBatchingScheduler
)

from isocline_infer.engine.scheduler_config import (
    SchedulerConfig
)


class FakeTokenizer:

    stop_token_ids = set()


@pytest.fixture
def model():

    torch.manual_seed(42)

    config = ModelConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=512
    )

    return QwenForCausalLM(
        config
    ).cuda().eval()


def make_scheduler(
    model,
    blocks=64,
    max_running=4,
    budget=16,
    chunk=4,
    prefix=False
):

    executor = BatchedModelExecutor(
        model,
        num_blocks=blocks,
        block_size=4
    )

    return ContinuousBatchingScheduler(

        executor,

        FakeTokenizer(),

        SchedulerConfig(

            max_running_requests=max_running,

            max_batched_tokens=budget,

            prefill_chunk_size=chunk,

            enable_prefix_cache=prefix
        )
    )


def request(name, prompt, output=8):

    return InferenceRequest(
        request_id=name,
        prompt_tokens=prompt,
        max_new_tokens=output,
        ignore_eos=True
    )


@torch.inference_mode()
def reference_generate(model, prompt, count):

    history = list(prompt)

    result = []

    for _ in range(count):

        ids = torch.tensor(
            [history],
            device="cuda",
            dtype=torch.long
        )

        logits = model(
            ids,
            last_token_only=True
        )

        token = logits[0, -1].argmax().item()

        result.append(token)

        history.append(token)

    return result


def test_multiple_requests(model):

    scheduler = make_scheduler(model)

    a = request("A", [1, 2, 3], 5)

    b = request("B", [11, 12, 13, 14, 15], 7)

    scheduler.submit(a)
    scheduler.submit(b)

    scheduler.run_until_complete()

    assert len(a.output_tokens) == 5
    assert len(b.output_tokens) == 7

    assert scheduler.stats()["max_batch_requests"] == 2


def test_greedy_parity(model):

    scheduler = make_scheduler(model)

    requests = [

        request("A", [1, 2, 3], 8),

        request("B", [11, 12, 13, 14], 8),

        request("C", [51, 52], 8)
    ]

    for r in requests:
        scheduler.submit(r)

    scheduler.run_until_complete()

    for r in requests:

        expected = reference_generate(
            model,
            r.prompt_tokens,
            r.max_new_tokens
        )

        assert r.output_tokens == expected


def test_chunked_prefill_no_early_sampling(model):

    scheduler = make_scheduler(
        model,
        chunk=4
    )

    r = request(
        "A",
        list(range(11)),
        4
    )

    scheduler.submit(r)

    assert scheduler.step() == []

    assert r.computed_length == 4

    assert scheduler.step() == []

    assert r.computed_length == 8

    events = scheduler.step()

    assert r.computed_length == 11

    assert len(events) == 1

    assert len(r.output_tokens) == 1


def test_token_budget(model):

    scheduler = make_scheduler(
        model,
        budget=8,
        chunk=8
    )

    for i in range(4):

        scheduler.submit(
            request(str(i), [i + 1] * 20, 4)
        )

    scheduler.run_until_complete()

    assert scheduler.stats()["max_batch_tokens"] <= 8


def test_continuous_admission(model):

    scheduler = make_scheduler(
        model,
        max_running=2
    )

    a = request("A", [1, 2], 1)

    b = request("B", [3, 4], 8)

    scheduler.submit(a)
    scheduler.submit(b)

    scheduler.step()

    assert a.status == "finished"

    assert b.status == "running"

    c = request("C", [5, 6], 4)

    # Arrives while B is still running.
    scheduler.submit(c)

    scheduler.step()

    assert c.first_token_time is not None

    assert b.status == "running"

    scheduler.run_until_complete()


def test_cancel_waiting_request(model):

    scheduler = make_scheduler(model)

    scheduler.submit(
        request("A", [1, 2, 3])
    )

    assert scheduler.cancel("A")

    assert not scheduler.has_work

    assert scheduler.finished["A"].status == "cancelled"


def test_cancel_running_request(model):

    scheduler = make_scheduler(model)

    scheduler.submit(
        request("A", [1, 2, 3], 10)
    )

    scheduler.step()

    assert scheduler.cancel("A")

    assert scheduler.executor.cache.allocator.num_used == 0


def test_oversized_request_rejected(model):

    scheduler = make_scheduler(
        model,
        blocks=4
    )

    with pytest.raises(ValueError):

        scheduler.submit(
            request("A", [1] * 16, 10)
        )


def test_prefix_reuse(model):

    scheduler = make_scheduler(
        model,
        prefix=True
    )

    common = [1, 2, 3, 4, 5, 6, 7, 8]

    a = request("A", common + [9], 2)

    scheduler.submit(a)

    scheduler.run_until_complete()

    b = request("B", common + [10], 2)

    scheduler.submit(b)

    scheduler.run_until_complete()

    assert b.reused_tokens >= 8

    scheduler.executor.clear_prefix_cache()

    assert scheduler.executor.cache.allocator.num_used == 0


def test_preemption_preserves_generation(model):

    scheduler = make_scheduler(
        model,
        blocks=3,
        max_running=2,
        budget=8,
        chunk=4
    )

    a = request("A", [1, 2, 3, 4], 9)

    b = request("B", [11, 12, 13, 14], 9)

    scheduler.submit(a)
    scheduler.submit(b)

    scheduler.run_until_complete(
        max_steps=500
    )

    assert scheduler.total_preemptions > 0

    for r in [a, b]:

        expected = reference_generate(
            model,
            r.prompt_tokens,
            r.max_new_tokens
        )

        assert r.output_tokens == expected

    assert scheduler.executor.cache.allocator.num_free == 3


def test_cleanup(model):

    scheduler = make_scheduler(model)

    for i in range(8):

        scheduler.submit(
            request(str(i), [i + 1] * 5, 4)
        )

    scheduler.run_until_complete()

    assert not scheduler.has_work

    assert len(scheduler.finished) == 8

    assert scheduler.executor.cache.allocator.num_used == 0

    scheduler.executor.cache.allocator.check_invariants()


def test_eos_stopping(model):

    scheduler = make_scheduler(model)

    prompt = [1, 2, 3]

    stop_token = reference_generate(
        model,
        prompt,
        1
    )[0]

    scheduler.tokenizer.stop_token_ids = {
        stop_token
    }

    r = InferenceRequest(
        request_id="A",
        prompt_tokens=prompt,
        max_new_tokens=10
    )

    scheduler.submit(r)

    scheduler.run_until_complete()

    assert len(r.output_tokens) == 1

    assert r.finish_reason == "stop"