from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class StrictModel(BaseModel):

    model_config = ConfigDict(
        extra="forbid"
    )


class ChatMessage(StrictModel):

    role: Literal[
        "system",
        "user",
        "assistant"
    ]

    content: str


class StreamOptions(StrictModel):

    include_usage: bool = False


class GenerationOptions(StrictModel):

    model: str

    max_tokens: int | None = Field(
        default=None,
        gt=0
    )

    temperature: float = 0.0

    top_p: float = 1.0

    n: Literal[1] = 1

    stream: bool = False

    stream_options: StreamOptions | None = None


class ChatCompletionRequest(GenerationOptions):

    messages: list[ChatMessage] = Field(
        min_length=1
    )

    max_completion_tokens: int | None = Field(
        default=None,
        gt=0
    )


class CompletionRequest(GenerationOptions):

    prompt: str