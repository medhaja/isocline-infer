"""Experimental packed FP16 gate/up policy; explicit benchmark preparation.

Never load or activate this path in a normal model load. A packed graph is
valid only while its model and packed weights remain immutable, as with
existing graph paths. Parameters retain the original checkpoint names.
"""
ROWS = frozenset((64,128,256))


def supported_rows(rows):
    return rows in ROWS


def prepare_packed_gate_up(model):
    import torch
    from isocline_infer.models.block_table_decode import eligible_model
    if not eligible_model(model,torch):
        raise ValueError("Packed gate/up requires ordinary FP16 Qwen2.5-0.5B")
    if torch.cuda.get_device_capability(model.lm_head.weight.device)!=(8,6):
        raise ValueError("Packed gate/up requires SM86")
    from isocline_infer.kernels.packed_swiglu import load_extension
    ext=load_extension()
    for layer in model.model.layers:
        layer.mlp.pack_gate_up(ext)
    return len(model.model.layers)


def configure_packed_gate_up(model,enabled):
    for layer in model.model.layers:
        mlp=layer.mlp
        if mlp._packed_gate_up_weight is None:
            raise ValueError("Prepare packed gate/up before switching mode")
        mlp._packed_gate_up_enabled=bool(enabled)
        mlp._packed_gate_up_calls=0


def activation_counts(model):
    return [layer.mlp._packed_gate_up_calls for layer in model.model.layers]
