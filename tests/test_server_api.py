import json

import pytest

from fastapi.testclient import TestClient

from isocline_infer.server.app import create_app

from isocline_infer.server.config import ServerConfig


MODEL = "qwen2.5-0.5b"


@pytest.fixture(scope="module")
def client():

    app = create_app(
        ServerConfig(
            num_blocks=128,
            max_running_requests=2,
            enable_prefix_cache=False
        )
    )

    with TestClient(app) as c:

        yield c


def chat_body(**kwargs):

    return {
        "model": MODEL,
        "messages": [
            {
                "role": "user",
                "content": "Explain GPUs."
            }
        ],
        "max_tokens": 16,
        "temperature": 0,
        **kwargs
    }


def test_health(client):

    response = client.get("/health")

    assert response.status_code == 200

    assert response.json()["status"] == "ok"


def test_models(client):

    response = client.get("/v1/models")

    assert response.status_code == 200

    assert response.json()["data"][0]["id"] == MODEL


def test_chat_completion(client):

    response = client.post(
        "/v1/chat/completions",
        json=chat_body()
    )

    assert response.status_code == 200

    result = response.json()

    assert result["object"] == "chat.completion"

    assert result["choices"][0]["message"][
        "role"
    ] == "assistant"

    assert result["usage"]["completion_tokens"] > 0


def test_raw_completion(client):

    response = client.post(
        "/v1/completions",
        json={
            "model": MODEL,
            "prompt": "The capital of India is",
            "max_tokens": 8,
            "temperature": 0
        }
    )

    assert response.status_code == 200

    assert "text" in response.json()["choices"][0]


def test_streaming_chat(client):

    with client.stream(
        "POST",
        "/v1/chat/completions",
        json=chat_body(
            stream=True,
            stream_options={
                "include_usage": True
            }
        )
    ) as response:

        assert response.status_code == 200

        chunks = []

        done = False

        for line in response.iter_lines():

            if not line.startswith("data: "):
                continue

            payload = line[6:]

            if payload == "[DONE]":

                done = True
                break

            chunks.append(
                json.loads(payload)
            )

    assert done

    assert chunks[0]["choices"][0]["delta"][
        "role"
    ] == "assistant"

    assert chunks[-1]["choices"] == []

    assert chunks[-1]["usage"] is not None

    assert chunks[-2]["choices"][0][
        "finish_reason"
    ] in {"stop", "length"}


def test_streaming_text_matches_nonstreaming(client):

    normal = client.post(
        "/v1/chat/completions",
        json=chat_body()
    ).json()

    expected = normal["choices"][0][
        "message"
    ]["content"]

    parts = []

    with client.stream(
        "POST",
        "/v1/chat/completions",
        json=chat_body(stream=True)
    ) as response:

        assert response.status_code == 200

        for line in response.iter_lines():

            if not line.startswith("data: "):
                continue

            payload = line[6:]

            if payload == "[DONE]":
                break

            chunk = json.loads(payload)

            if chunk.get("choices"):

                delta = chunk["choices"][0][
                    "delta"
                ]

                parts.append(
                    delta.get("content", "")
                )

    assert "".join(parts) == expected


def test_invalid_model(client):

    response = client.post(
        "/v1/chat/completions",
        json=chat_body(model="unknown")
    )

    assert response.status_code == 400


def test_unsupported_sampling(client):

    response = client.post(
        "/v1/chat/completions",
        json=chat_body(temperature=0.7)
    )

    assert response.status_code == 400


def test_invalid_output_length(client):

    response = client.post(
        "/v1/chat/completions",
        json=chat_body(max_tokens=-1)
    )

    assert response.status_code == 400


def test_cancel_unknown_request(client):

    response = client.delete(
        "/v1/requests/nonexistent"
    )

    assert response.status_code == 404


def test_metrics(client):

    response = client.get("/metrics")

    assert response.status_code == 200

    assert "generated_tokens" in response.json()