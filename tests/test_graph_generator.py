
import pytest
import torch

from isocline_infer.config import ModelConfig

from isocline_infer.models.qwen import QwenForCausalLM

from isocline_infer.engine.graph_executor import (
    CUDAGraphExecutor
)

from isocline_infer.engine.graph_generator import (
    GraphGenerator
)

from isocline_infer.engine.graph_sampler import (
    SamplingConfig
)


class FakeTokenizer:

    def __init__(self):

        self.stop_token_ids = set()

    def decode(self, tokens):

        return " ".join(
            str(token)
            for token in tokens
        )


@pytest.fixture(scope="module")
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


@pytest.fixture(scope="module")
def graph_executor(model):

    return CUDAGraphExecutor(

        model,

        capacity=64,

        sampling_config=SamplingConfig(),

        mode="graph_full"
    )


@pytest.fixture
def generator(graph_executor):

    return GraphGenerator(
        graph_executor,
        FakeTokenizer()
    )


def test_generation_length(generator):

    result = generator.generate(

        [1, 2, 3, 4],

        max_new_tokens=16,

        poll_interval=4,

        ignore_eos=True
    )

    assert result.generated_tokens == 16

    assert result.executed_tokens == 16

    assert result.discarded_tokens == 0

    assert result.finish_reason == "length"


def test_position_accounting(generator):

    prompt = [1, 2, 3, 4]

    result = generator.generate(

        prompt,

        max_new_tokens=12,

        ignore_eos=True
    )

    executor = generator.executor

    expected = len(prompt) + 12 - 1

    assert executor.cache.length == expected

    assert executor.cache.position.item() == expected

    assert executor.output_position.item() == 12


def test_graph_reuse(generator):

    executor = generator.executor

    original_graph = executor.graph

    original_count = executor.capture_count

    input_ptr = executor.static_input.data_ptr()

    cache_ptr = executor.cache.keys.data_ptr()

    generator.generate(
        [1, 2, 3],
        max_new_tokens=8
    )

    generator.generate(
        [4, 5, 6, 7, 8],
        max_new_tokens=16
    )

    assert executor.graph is original_graph

    assert executor.capture_count == original_count

    assert executor.static_input.data_ptr() == input_ptr

    assert executor.cache.keys.data_ptr() == cache_ptr


def test_polling_equivalence(generator):

    prompt = [1, 2, 3, 4]

    a = generator.generate(

        prompt,

        max_new_tokens=16,

        poll_interval=1
    )

    b = generator.generate(

        prompt,

        max_new_tokens=16,

        poll_interval=8
    )

    assert a.token_ids == b.token_ids


def test_eager_graph_equivalence(model, generator):

    eager_executor = CUDAGraphExecutor(

        model,

        capacity=64,

        sampling_config=SamplingConfig(),

        mode="eager"
    )

    eager_generator = GraphGenerator(

        eager_executor,

        FakeTokenizer()
    )

    a = eager_generator.generate(

        [1, 2, 3, 4],

        max_new_tokens=12
    )

    b = generator.generate(

        [1, 2, 3, 4],

        max_new_tokens=12
    )

    assert a.token_ids == b.token_ids


def test_request_isolation(generator):

    a = generator.generate(

        [1, 2, 3],

        max_new_tokens=8
    )

    generator.generate(

        [44, 55, 66, 77, 88],

        max_new_tokens=16
    )

    b = generator.generate(

        [1, 2, 3],

        max_new_tokens=8
    )

    assert a.token_ids == b.token_ids


def test_first_token_eos(generator):

    result = generator.generate(

        [1, 2, 3],

        max_new_tokens=1
    )

    generator.tokenizer.stop_token_ids = {
        result.token_ids[0]
    }

    stopped = generator.generate(

        [1, 2, 3],

        max_new_tokens=16
    )

    assert stopped.generated_tokens == 1

    assert stopped.finish_reason == "stop"

    assert stopped.discarded_tokens == 0


def test_capacity_validation(generator):

    with pytest.raises(ValueError):

        generator.generate(

            [1] * 60,

            max_new_tokens=10
        )


def test_single_token(generator):

    result = generator.generate(

        [1, 2, 3],

        max_new_tokens=1
    )

    assert result.generated_tokens == 1

    assert result.tpot_ms == 0.0

    assert result.ttft_ms > 0


def test_seeded_stochastic_generation(model):

    executor = CUDAGraphExecutor(

        model,

        capacity=64,

        sampling_config=SamplingConfig(

            temperature=0.7,

            top_k=20,

            top_p=0.9
        ),

        mode="graph_full"
    )

    generator = GraphGenerator(
        executor,
        FakeTokenizer()
    )

    a = generator.generate(

        [1, 2, 3],

        max_new_tokens=12,

        seed=42
    )

    b = generator.generate(

        [1, 2, 3],

        max_new_tokens=12,

        seed=42
    )

    assert a.token_ids == b.token_ids

def test_chunked_eos_overshoot():

    class MockExecutor:

        capacity = 64
        device = torch.device("cuda")
        capture_ms = 0.0
        capture_count = 1

        def prefill(self, input_ids):
            self.outputs = [10]

        def replay_steps(self, n):

            continuation = [20, 99, 30, 40]

            self.outputs.extend(
                continuation[:n]
            )

        def read_outputs(self, start, end):

            return self.outputs[start:end]

    tokenizer = FakeTokenizer()

    tokenizer.stop_token_ids = {99}

    generator = GraphGenerator(
        MockExecutor(),
        tokenizer
    )

    result = generator.generate(

        [1, 2, 3],

        max_new_tokens=10,

        poll_interval=4
    )

    assert result.token_ids == [10, 20, 99]

    assert result.generated_tokens == 3

    assert result.executed_tokens == 5

    assert result.discarded_tokens == 2

    assert result.finish_reason == "stop"