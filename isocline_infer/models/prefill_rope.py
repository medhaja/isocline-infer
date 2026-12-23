"""Experimental shared RoPE coefficients for trusted direct attention batches."""
import os

FLAG="ISOCLINE_INFER_EXPERIMENTAL_PREFILL_ROPE"
MODES=("off","shared","fused")
DECODE_FLAG="ISOCLINE_INFER_EXPERIMENTAL_DECODE_ROPE"


def mode_for(batch):
    mode=os.environ.get(FLAG,"off")
    if mode not in MODES:
        raise ValueError("Unsupported prefill RoPE mode")
    return mode if getattr(batch,"mixed_prefill_metadata",None) is not None else "off"


def decode_mode_for(batch,metadata):
    from isocline_infer.models.block_table_decode import BlockTableDecode
    mode=os.environ.get(DECODE_FLAG,"off")
    if mode not in ("off","fused"):
        raise ValueError("Unsupported decode RoPE mode")
    if (mode=="fused" and isinstance(metadata,BlockTableDecode) and metadata.ragged
            and getattr(batch,"mixed_prefill_metadata",None) is None
            and 1<=batch.num_tokens<=256 and metadata.table.shape[0]==batch.num_tokens):
        return mode
    return "off"


def prepare(model,batch,hidden,mode,*,decode=False):
    """One original PyTorch RoPE calculation, shared across all layers."""
    import torch
    if mode not in ("shared","fused") or not hidden.is_cuda or hidden.dtype!=torch.float16:
        raise ValueError("Expected experimental FP16 prefill RoPE")
    if torch.is_grad_enabled() or (not decode and torch.cuda.is_current_stream_capturing()):
        raise ValueError("Experimental prefill RoPE is eager inference only")
    ropes=[layer.self_attn.rope for layer in model.layers]
    if not ropes or any(r.head_dim!=64 or r.base!=ropes[0].base for r in ropes):
        raise ValueError("All layers must use the same D64 rotary embedding")
    cos,sin=ropes[0](hidden,batch.positions.unsqueeze(0))
    return mode,cos,sin
