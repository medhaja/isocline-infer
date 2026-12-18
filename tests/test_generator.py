
import pytest

from isocline_infer.models.weight_loader import load_model
from isocline_infer.models.tokenizer import Tokenizer
from isocline_infer.engine.generator import Generator


@pytest.fixture(scope="module")
def engine():

    path = "models/qwen-0.5b"

    model = load_model(path)

    tokenizer = Tokenizer(path)

    return Generator(model, tokenizer)


def test_generation(engine):

    tokens = engine.tokenizer.encode(
        "The capital of India is"
    )

    result = engine.generate(
        tokens,
        max_new_tokens=8,
        temperature=0
    )

    assert 1 <= result.generated_tokens <= 8

    assert result.ttft_ms > 0

    assert result.tokens_per_second > 0

    assert result.finish_reason in {
        "stop", "length"
    }


def test_greedy_determinism(engine):

    tokens = engine.tokenizer.encode(
        "Once upon a time"
    )

    a = engine.generate(
        tokens,
        max_new_tokens=5,
        temperature=0
    )

    b = engine.generate(
        tokens,
        max_new_tokens=5,
        temperature=0
    )

    assert a.token_ids == b.token_ids


def test_single_token(engine):

    tokens = engine.tokenizer.encode(
        "The sun is"
    )

    result = engine.generate(
        tokens,
        max_new_tokens=1
    )

    assert result.generated_tokens == 1

    assert result.tpot_ms == 0


def test_empty_prompt(engine):

    with pytest.raises(ValueError):

        engine.generate(
            [],
            max_new_tokens=10
        )
