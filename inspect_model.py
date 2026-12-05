import json
from safetensors import safe_open

model_path = "models/qwen-0.5b"

with open(f"{model_path}/config.json") as f:
    config = json.load(f)

print(json.dumps(config, indent=2))

with safe_open(
    f"{model_path}/model.safetensors",
    framework="pt",
    device="cpu"
) as f:

    total_params = 0

    for name in f.keys():
        tensor = f.get_tensor(name)
        total_params += tensor.numel()

        print(
            f"{name:60}",
            str(list(tensor.shape)),
            tensor.dtype
        )

    print("Stored parameters:", total_params)