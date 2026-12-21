
import os
from pathlib import Path

import torch
from safetensors import safe_open

from isocline_infer.config import ModelConfig
from isocline_infer.models.qwen import QwenForCausalLM


def load_model(
    model_path,
    device="cuda",
    dtype=torch.float16,
    *,
    weight_quantization=None
):

    # Explicit argument overrides the startup environment flag.
    if weight_quantization is None:
        weight_quantization = os.environ.get(
            "ISOCLINE_INFER_WEIGHT_QUANTIZATION", "fp16"
        )
    # ISOCLINE_INFER_STREAMING_INT4_M7A
    if weight_quantization == "int4_stream":
        from isocline_infer.models.streaming_int4_loader import load_streaming_int4
        return load_streaming_int4(model_path, device=device, dtype=dtype)
    # ISOCLINE_INFER_PACKED_CHECKPOINT_V9
    if weight_quantization == "checkpoint":
        from isocline_infer.models.quantized_checkpoint import load_quantized_checkpoint

        checkpoint_path = os.environ.get("ISOCLINE_INFER_QUANTIZED_CHECKPOINT") or model_path
        return load_quantized_checkpoint(
            checkpoint_path, assets_path=model_path, device=device, dtype=dtype
        )

    if weight_quantization not in ("fp16", "int8", "int4", "mixed"):
        raise ValueError(
            f"Unsupported weight quantization: {weight_quantization!r}; "
            "expected fp16, int8, int4, int4_stream, mixed or checkpoint"
        )

    # ISOCLINE_INFER_INT4_NATIVE_V5
    int4_dispatch = None
    if weight_quantization == "int4":
        from isocline_infer.models.int4_native_model import prepare_int4_backend

        group_size = int(os.environ.get("ISOCLINE_INFER_INT4_GROUP_SIZE", "128"))
        int4_dispatch = prepare_int4_backend(device, dtype, group_size)

    # ISOCLINE_INFER_MIXED_NATIVE_V7
    mixed_plan = None
    if weight_quantization == "mixed":
        from isocline_infer.models.native_mixed_quantization import prepare_native_mixed

        mixed_plan = prepare_native_mixed(device, dtype)

    model_path = Path(model_path)

    config = ModelConfig.from_pretrained(
        model_path
    )

    # Create architecture without allocating
    # actual parameter storage.
    with torch.device("meta"):
        model = QwenForCausalLM(config)

    expected_state = model.state_dict()

    state_dict = {}

    weight_files = sorted(
        model_path.glob("model*.safetensors")
    )

    if not weight_files:
        raise FileNotFoundError(
            "No Safetensors weight files found"
        )

    for weight_file in weight_files:

        print(f"Loading {weight_file.name}")

        with safe_open(
            str(weight_file),
            framework="pt",
            device="cpu"
        ) as f:

            for name in f.keys():

                if name not in expected_state:
                    raise ValueError(
                        f"Unexpected weight: {name}"
                    )

                if name in state_dict:
                    raise ValueError(
                        f"Duplicate weight: {name}"
                    )

                tensor = f.get_tensor(name)

                if tensor.shape != expected_state[name].shape:
                    raise ValueError(
                        f"Shape mismatch for {name}: "
                        f"{tensor.shape} vs "
                        f"{expected_state[name].shape}"
                    )

                state_dict[name] = tensor.to(
                    device=device,
                    dtype=dtype
                )

    # Handle tied embedding weights.
    if config.tie_word_embeddings:

        embed_key = "model.embed_tokens.weight"
        head_key = "lm_head.weight"

        if embed_key not in state_dict:
            raise ValueError(
                "Missing token embedding weights"
            )

        if head_key in state_dict:
            if not torch.equal(
                state_dict[embed_key],
                state_dict[head_key]
            ):
                raise ValueError(
                    "Tied weights are inconsistent"
                )

        state_dict[head_key] = state_dict[embed_key]

    model.load_state_dict(
        state_dict,
        strict=True,
        assign=True
    )

    # assign=True can replace Parameter objects.
    # Explicitly restore parameter sharing.
    if config.tie_word_embeddings:
        model.tie_weights()

    for name, param in model.named_parameters():

        if param.is_meta:
            raise RuntimeError(
                f"Uninitialized parameter: {name}"
            )

    del state_dict

    model.requires_grad_(False)
    model.eval()

    if (weight_quantization == "fp16" and
            os.environ.get("ISOCLINE_INFER_PACKED_QKV", "0") == "1"):
        enable_packed_qkv(model)

    w8a8_mode = os.environ.get("ISOCLINE_INFER_W8A8_MODE", "off")
    if w8a8_mode != "off":
        if weight_quantization != "fp16" or os.environ.get("ISOCLINE_INFER_PACKED_QKV", "0") != "0":
            raise ValueError("W8A8 experimental mode requires isolated FP16 baseline")
        if w8a8_mode.startswith("smooth_"):
            from isocline_infer.models.w8a8_smoothing import enable_smoothed_w8a8
            enable_smoothed_w8a8(model, model_path, w8a8_mode)
        else:
            from isocline_infer.models.w8a8_model import enable_w8a8
            enable_w8a8(model, w8a8_mode)

    graph_plan = os.environ.get("ISOCLINE_INFER_W8A8_GRAPH_PLAN","")
    if graph_plan:
        from isocline_infer.models.w8a8_decode_adaptive import parse_serving_plan,activate_width_plan
        from isocline_infer.models.w8a8_decode_model import prepare
        import json
        if w8a8_mode!="smooth_combined" or weight_quantization!="fp16":
            raise ValueError("Experimental W8A8 graph plan requires smoothed FP16 source")
        selected=parse_serving_plan(graph_plan)
        added=prepare(model)
        activate_width_plan(model,selected,graph_only=True)
        print("[Isocline Infer] W8A8 graph plan: "+json.dumps(dict(plan=selected,additional_bytes=added)),flush=True)

    if weight_quantization == "int8":
        from isocline_infer.models.quantization import quantize_model_int8

        report = quantize_model_int8(model)
        mib = 1024 ** 2
        print(
            "[Isocline Infer] Weight quantization: INT8 reference (FP32 scales)",
            flush=True
        )
        print(
            f"[Isocline Infer] Quantized linear layers: {report.layers}; "
            f"weight elements: {report.weight_elements:,}; "
            f"persistent weight storage: {report.original_bytes / mib:.2f} -> "
            f"{report.quantized_bytes / mib:.2f} MiB "
            f"(saved {report.saved_bytes / mib:.2f} MiB)",
            flush=True
        )

    # ISOCLINE_INFER_INT4_REFERENCE_V1
    if weight_quantization == "int4":
        from isocline_infer.models.int4_quantization import quantize_model_int4

        report = quantize_model_int4(model, group_size)
        if int4_dispatch is not None:
            from isocline_infer.models.int4_native_model import enable_native_model_int4

            native_count = enable_native_model_int4(model, int4_dispatch)
            if native_count != report.layers:
                raise RuntimeError("Not every quantized INT4 projection received the native backend")
            print(f"[Isocline Infer] INT4 backend: adaptive; native modules: {native_count}/{report.layers}", flush=True)
        else:
            print("[Isocline Infer] INT4 backend: reference", flush=True)
        mib = 1024 ** 2
        print(
            f"[Isocline Infer] Weight quantization: INT4 packed W4A16 (group_size={group_size}, FP32 scales)",
            flush=True
        )
        print(
            f"[Isocline Infer] Quantized linear layers: {report.layers}; "
            f"weight elements: {report.weight_elements:,}; "
            f"persistent weight storage: {report.original_bytes / mib:.2f} -> "
            f"{report.quantized_bytes / mib:.2f} MiB "
            f"(saved {report.saved_bytes / mib:.2f} MiB)",
            flush=True
        )

    if mixed_plan is not None:
        from isocline_infer.models.native_mixed_quantization import quantize_native_mixed_model

        quantize_native_mixed_model(model, mixed_plan)

    return model


def enable_packed_qkv(model):
    """Explicit opt-in; called after dense checkpoint load, before graphs."""
    from isocline_infer.models.attention import Attention
    modules = [m for m in model.modules() if isinstance(m, Attention)]
    if len(modules) != 24 or any(
            m.hidden_size != 896 or m.num_heads != 14 or m.num_kv_heads != 2
            for m in modules):
        raise ValueError("Packed QKV supports the measured 24-layer 0.5B geometry only")
    w = modules[0].q_proj.weight
    if not w.is_cuda or torch.cuda.get_device_capability(w.device) != (8, 6):
        raise ValueError("Packed QKV supports SM86 CUDA only")
    for m in modules:
        m.pack_qkv()
    print(f"[Isocline Infer] Packed QKV enabled: {len(modules)} layers; rows=1,8,32,512,4096",flush=True)
    return len(modules)
