
import torch

from torch.profiler import (
    profile,
    ProfilerActivity,
    record_function
)

from isocline_infer.models.weight_loader import load_model


model = load_model(
    "models/qwen-0.5b"
)

input_ids = torch.randint(
    0,
    model.config.vocab_size,
    (1, 128),
    device="cuda"
)

with torch.inference_mode():

    for _ in range(10):

        model(
            input_ids,
            last_token_only=True
        )

    torch.cuda.synchronize()

    with profile(
        activities=[
            ProfilerActivity.CPU,
            ProfilerActivity.CUDA
        ],
        record_shapes=True,
        profile_memory=True
    ) as prof:

        for _ in range(5):

            with record_function(
                "isocline_infer_forward"
            ):

                model(
                    input_ids,
                    last_token_only=True
                )

        torch.cuda.synchronize()


print("\n--- GPU execution ---")

print(
    prof.key_averages().table(
        sort_by="self_cuda_time_total",
        row_limit=30
    )
)

print("\n--- CPU execution ---")

print(
    prof.key_averages().table(
        sort_by="self_cpu_time_total",
        row_limit=30
    )
)

prof.export_chrome_trace(
    "isocline_infer_trace.json"
)
