from isocline_infer.models.weight_loader import load_model
from isocline_infer.memory.budget import estimate_cache_capacity

model = load_model("models/qwen-0.5b")

for batch_size in [1, 2, 4, 8, 16, 32]:

    budget = estimate_cache_capacity(
        model,
        batch_size=batch_size
    )

    print(
        f"Batch={batch_size:2d} | "
        f"Free={budget.free_memory_bytes / 1024**2:.1f} MiB | "
        f"Max estimated capacity={budget.max_capacity} tokens"
    )