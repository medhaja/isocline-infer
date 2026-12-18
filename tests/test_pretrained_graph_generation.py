
from isocline_infer.models.weight_loader import load_model

from isocline_infer.models.tokenizer import Tokenizer

from isocline_infer.engine.graph_executor import (
    CUDAGraphExecutor
)

from isocline_infer.engine.graph_generator import (
    GraphGenerator
)

from isocline_infer.engine.graph_sampler import (
    SamplingConfig
)


def test_pretrained_graph_generation():

    path = "models/qwen-0.5b"

    model = load_model(path)

    tokenizer = Tokenizer(path)

    config = SamplingConfig(
        temperature=0.0
    )

    eager = GraphGenerator(

        CUDAGraphExecutor(

            model,

            capacity=256,

            sampling_config=config,

            mode="eager"
        ),

        tokenizer
    )

    graph = GraphGenerator(

        CUDAGraphExecutor(

            model,

            capacity=256,

            sampling_config=config,

            mode="graph_full"
        ),

        tokenizer
    )

    messages = [

        {
            "role": "system",
            "content": "You are a helpful assistant."
        },

        {
            "role": "user",
            "content": "Explain CUDA in two sentences."
        }
    ]

    tokens = tokenizer.encode_chat(messages)

    a = eager.generate(

        tokens,

        max_new_tokens=32,

        poll_interval=1
    )

    b = graph.generate(

        tokens,

        max_new_tokens=32,

        poll_interval=8
    )

    print("\nEager:", a.text)

    print("\nGraph:", b.text)

    print(
        "\nToken agreement:",
        a.token_ids == b.token_ids
    )

    print(
        "Eager throughput:",
        a.tokens_per_second
    )

    print(
        "Graph throughput:",
        b.tokens_per_second
    )

    assert a.token_ids == b.token_ids

    assert b.generated_tokens > 0

    assert b.capture_count == 1
