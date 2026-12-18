import pytest
import torch

from isocline_infer.config import ModelConfig
from isocline_infer.models.qwen import QwenForCausalLM
from isocline_infer.engine.prefix_executor import PrefixModelExecutor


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


@pytest.fixture
def executor(model):

    return PrefixModelExecutor(
        model,
        num_blocks=32,
        block_size=4
    )


def ids(tokens):

    return torch.tensor(
        [tokens],
        device="cuda",
        dtype=torch.long
    )


@torch.inference_mode()
def test_warm_prefill_parity(model, executor):

    prefix = list(range(12))

    a = executor.create_request("A")

    executor.prefill(a, ids(prefix + [21, 22]))

    executor.release_request(a)

    b = executor.create_request("B")

    tokens = prefix + [31, 32, 33]

    actual = executor.prefill(b, ids(tokens))

    expected = model(
        ids(tokens),
        last_token_only=True
    )

    assert executor.last_hit_tokens == 12

    torch.testing.assert_close(
        actual,
        expected,
        atol=1e-4,
        rtol=1e-4
    )


@torch.inference_mode()
def test_warm_decode_parity(model, executor):

    prompt = list(range(13))

    a = executor.create_request("A")

    executor.prefill(a, ids(prompt))

    executor.release_request(a)

    b = executor.create_request("B")

    executor.prefill(b, ids(prompt))

    actual = executor.decode(b, ids([44]))

    expected = model(
        ids(prompt + [44]),
        last_token_only=True
    )

    torch.testing.assert_close(
        actual,
        expected,
        atol=1e-4,
        rtol=1e-4
    )


@torch.inference_mode()
def test_copy_on_write(model, executor):

    a = executor.create_request("A")

    prompt = [1, 2, 3, 4, 5, 6]

    executor.prefill(a, ids(prompt))

    b = executor.fork_request(a, "B")

    old_tail = a.block_table[-1]

    assert b.block_table[-1] == old_tail

    actual_b = executor.decode(b, ids([91]))

    assert b.block_table[-1] != old_tail

    assert a.block_table[-1] == old_tail

    expected_b = model(
        ids(prompt + [91]),
        last_token_only=True
    )

    torch.testing.assert_close(
        actual_b,
        expected_b,
        atol=1e-4,
        rtol=1e-4
    )

    actual_a = executor.decode(a, ids([92]))

    expected_a = model(
        ids(prompt + [92]),
        last_token_only=True
    )

    torch.testing.assert_close(
        actual_a,
        expected_a,
        atol=1e-4,
        rtol=1e-4
    )

    assert executor.cow_count == 1

    assert a.block_table[0] == b.block_table[0]


def test_aligned_fork_requires_no_copy(executor):

    a = executor.create_request("A")

    executor.prefill(a, ids([1, 2, 3, 4]))

    b = executor.fork_request(a, "B")

    executor.decode(b, ids([5]))

    assert executor.cow_count == 0

    assert a.block_table[0] == b.block_table[0]

    assert len(b.block_table) == 2


def test_shared_memory_accounting(executor):

    a = executor.create_request("A")

    executor.prefill(a, ids(list(range(9))))

    b = executor.fork_request(a, "B")

    stats = executor.memory_stats()

    assert stats["logical_tokens"] == 18

    assert stats["physical_valid_tokens"] == 9

    assert stats["used_physical_blocks"] == 3

    assert stats["unused_assigned_slots"] == 3


def test_full_cleanup(executor):

    a = executor.create_request("A")

    executor.prefill(a, ids(list(range(9))))

    b = executor.fork_request(a, "B")

    executor.release_request(a)
    executor.release_request(b)

    assert executor.cache.allocator.num_used > 0

    executor.clear_prefix_cache()

    assert executor.cache.allocator.num_free == 32

    executor.cache.allocator.check_invariants()


def test_prefix_disabled(executor):

    tokens = list(range(9))

    a = executor.create_request("A")

    executor.prefill(a, ids(tokens))

    executor.release_request(a)

    b = executor.create_request("B")

    executor.prefill(
        b,
        ids(tokens),
        use_prefix=False
    )

    assert executor.last_hit_tokens == 0