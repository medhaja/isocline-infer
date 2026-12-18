import torch

from isocline_infer.models.weight_loader import load_model
from isocline_infer.engine.prefix_executor import PrefixModelExecutor


@torch.inference_mode()
def main():

    model = load_model("models/qwen-0.5b")

    executor = PrefixModelExecutor(
        model,
        num_blocks=2048,
        block_size=16
    )

    prefix = [1] * 1024

    request_count = 16

    suffix_length = 128

    for enabled in [False, True]:

        executor.clear_prefix_cache()

        states = []

        try:

            for i in range(request_count):

                state = executor.create_request(
                    f"req-{i}"
                )

                states.append(state)

                tokens = prefix + (
                    [100 + i] * suffix_length
                )

                input_ids = torch.tensor(
                    [tokens],
                    device="cuda",
                    dtype=torch.long
                )

                executor.prefill(
                    state,
                    input_ids,
                    use_prefix=enabled
                )

            torch.cuda.synchronize()

            print(
                "\nPrefix caching:",
                enabled
            )

            for key, value in (
                executor.memory_stats().items()
            ):

                print(f"{key}: {value}")

        finally:

            for state in states:

                if not state.closed:

                    executor.release_request(state)

            executor.clear_prefix_cache()

        assert executor.cache.allocator.num_free == 2048


if __name__ == "__main__":
    main()