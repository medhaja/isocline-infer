import pytest

from isocline_infer.models.tokenizer import Tokenizer

from isocline_infer.server.streaming import (
    IncrementalDetokenizer,
    decode_text,
    sse,
    usage
)


@pytest.fixture(scope="module")
def tokenizer():

    return Tokenizer("models/qwen-0.5b")


@pytest.mark.parametrize("text", [
    "Hello, world!",
    "GPU inference is fast.",
    "ನಮಸ್ಕಾರ, ಹೇಗಿದ್ದೀರಾ?",
    "你好世界",
    "Hello 😀🚀",
    "Python:\n    print('hello')"
])
def test_streaming_text_parity(tokenizer, text):

    ids = tokenizer.encode(text)

    decoder = IncrementalDetokenizer(tokenizer)

    chunks = [
        decoder.push(token_id)
        for token_id in ids
    ]

    chunks.append(decoder.finish())

    actual = "".join(chunks)

    expected = decode_text(
        tokenizer,
        ids
    )

    assert actual == expected


def test_sse_framing():

    event = sse({"text": "hello"})

    assert event.startswith("data: ")

    assert event.endswith("\n\n")


def test_usage():

    assert usage(128, 32) == {
        "prompt_tokens": 128,
        "completion_tokens": 32,
        "total_tokens": 160
    }


def test_special_token_decoding(tokenizer):

    ids = tokenizer.encode("Hello")

    ids.append(
        tokenizer.tokenizer.eos_token_id
    )

    decoder = IncrementalDetokenizer(tokenizer)

    chunks = [
        decoder.push(t)
        for t in ids
    ]

    chunks.append(decoder.finish())

    assert "".join(chunks) == decode_text(
        tokenizer,
        ids
    )