"""Conservative opt-in policy and trusted metadata for SM86 FP16 direct GQA."""
from dataclasses import dataclass
import os

FLAG = "ISOCLINE_INFER_BLOCK_TABLE_GQA"
GRAPH_FLAG = "ISOCLINE_INFER_BLOCK_TABLE_GQA_GRAPH"
WIDE_FLAG = "ISOCLINE_INFER_EXPERIMENTAL_WIDE_BLOCK_GRAPH"
WIDE_ROWS = (384, 512)
RAGGED_FLAG = "ISOCLINE_INFER_EXPERIMENTAL_RAGGED_BLOCK_GRAPH"
RAGGED_ROWS = (16, 32, 64, 128, 256)
RAGGED_BUCKETS = (64, 128, 256, 512)
DYNAMIC_FLAG = "ISOCLINE_INFER_EXPERIMENTAL_DYNAMIC_BLOCK_GRAPH"
ANY_LENGTHS_FLAG = "ISOCLINE_INFER_BLOCK_TABLE_ANY_LENGTHS"
DYNAMIC_EAGER_FLAG = "ISOCLINE_INFER_EXPERIMENTAL_DYNAMIC_EAGER_FALLBACK"
MIXED_FLAG = "ISOCLINE_INFER_EXPERIMENTAL_MIXED_BLOCK_GQA"
COVERAGE_FLAG = "ISOCLINE_INFER_EXPERIMENTAL_GRAPH_COVERAGE"
COVERAGE_ROWS = (1,2,4,8,16,32,64,128,256)
# A power-of-two ceiling with <=2x padding needs at most 127 dummy rows.
DYNAMIC_SCRATCH_BLOCKS = 128


@dataclass(frozen=True)
class BlockTableDecode:
    table: object
    lengths: object
    ragged: bool = False


def supported_geometry(rows, width, block_size):
    # Restrict the initial serving integration to the measured high-batch
    # Qwen regime. Context widths grow by one at each decode step.
    if block_size != 16 or width < 2:
        return False
    if rows in (64, 128, 256):
        return width <= 512
    return (os.environ.get(WIDE_FLAG, "0") == "1" and rows in WIDE_ROWS
            and width <= 256 and rows*width <= 131072)


def dynamic_rows_enabled():
    return (os.environ.get(RAGGED_FLAG,"0")=="1"
            and os.environ.get(DYNAMIC_FLAG,"0")=="1")


def coverage_mode():
    mode=os.environ.get(COVERAGE_FLAG,"off")
    if mode not in ("off","relaxed","complete"):
        raise ValueError("Invalid experimental graph coverage mode")
    return mode if dynamic_rows_enabled() else "off"


def dynamic_graph_bucket(rows):
    """Default <=50% extra rows; opt-in ceiling <=100%, including small rows."""
    mode=coverage_mode()
    minimum=1 if mode=="complete" else 16
    if not dynamic_rows_enabled() or not minimum<=rows<=256:
        return None
    buckets=COVERAGE_ROWS if mode=="complete" else RAGGED_ROWS
    size=next(b for b in buckets if b>=rows)
    allowed=(size<=2*rows and size-rows<=DYNAMIC_SCRATCH_BLOCKS) if mode!="off" else 2*size<=3*rows
    return size if allowed else None


def any_lengths():
    """Accept every mix of context lengths, and any row count in mixed steps.

    Refused rows cost far more than padding: a mixed step then runs attention
    one request at a time in every layer, and a decode step gets no graph. The
    kernel never reads padded slots, so padding only costs some arithmetic.
    """
    value=os.environ.get(ANY_LENGTHS_FLAG,"0")
    if value not in ("0","1"):
        raise ValueError(f"{ANY_LENGTHS_FLAG} must be 0 or 1")
    return value=="1" and dynamic_rows_enabled()


def ragged_bucket(rows,lengths,block_size,*,coverage=True):
    """Opt-in exact rows and logical context buckets. Small rows only for
    explicitly extended pure-decode graph metadata, never mixed planning,
    unless any_lengths() lifts both limits.
    """
    if any_lengths():
        if block_size!=16 or not 1<=rows<=256 or len(lengths)!=rows or min(lengths)<2:
            return None
        return next((w for w in RAGGED_BUCKETS if w>=max(lengths)),None)
    minimum=1 if coverage and coverage_mode()=="complete" else 16
    if (os.environ.get(RAGGED_FLAG,"0")!="1" or block_size!=16
            or (rows not in RAGGED_ROWS and not (dynamic_rows_enabled() and minimum<=rows<=256))
            or len(lengths)!=rows
            or not lengths or min(lengths)<2):
        return None
    width=next((w for w in RAGGED_BUCKETS if w>=max(lengths)),None)
    if width is None or rows*width>131072 or rows*width>2*sum(lengths):
        return None
    return width


def block_graph_key(batch, *, dynamic=False):
    """Exact or explicitly bucketed rows; retain the real logical lengths."""
    meta = getattr(batch, "block_decode_metadata", None)
    if not isinstance(meta, BlockTableDecode):
        return None
    rows = batch.num_tokens
    if rows <= 0 or len(batch.segments) != rows:
        return None
    if meta.ragged:
        lengths=[s.past_length+1 for s in batch.segments]
        width=ragged_bucket(rows,lengths,16,coverage=dynamic)
        if (width is None or any(s.start!=i or s.query_length!=1
                or s.read_slots.numel()!=lengths[i] for i,s in enumerate(batch.segments))
                or tuple(meta.table.shape)!=(rows,width//16)
                or tuple(meta.lengths.shape)!=(rows,)):
            return None
        size=dynamic_graph_bucket(rows) if dynamic else rows
        if size is None or size*width>131072:
            return None
        return size,width
    width = batch.segments[0].past_length + 1
    if (not supported_geometry(rows,width,16) or any(
            s.start != i or s.query_length != 1 or s.past_length+1 != width
            or s.read_slots.numel() != width for i,s in enumerate(batch.segments))):
        return None
    blocks = (width+15)//16
    if tuple(meta.table.shape) != (rows,blocks) or tuple(meta.lengths.shape) != (rows,):
        return None
    return rows, blocks*16


def eligible_model(model, torch):
    """Only unquantized FP16 Qwen2.5-0.5B, not W8A8 or compressed weights."""
    from isocline_infer.models.qwen import QwenForCausalLM
    if type(model) is not QwenForCausalLM or model.training:
        return False
    cfg = model.config
    if (cfg.hidden_size, cfg.num_attention_heads, cfg.num_key_value_heads,
            cfg.head_dim, cfg.num_hidden_layers, cfg.vocab_size) != (896,14,2,64,24,151936):
        return False
    if (getattr(model, "w8a8_mode", "off") != "off"
            or getattr(model, "w8a8_decode_graph_widths", None)):
        return False

    def fp16_linear(module):
        return type(module) is torch.nn.Linear and module.weight.dtype == torch.float16

    if not fp16_linear(model.lm_head):
        return False
    for layer in model.model.layers:
        attn, mlp = layer.self_attn, layer.mlp
        if any(getattr(attn, name, None) is not None for name in
               ("w8a8_qkv", "w8a8_decode_qkv")):
            return False
        if any(getattr(mlp, name, None) is not None for name in
               ("w4a8_mlp", "w8a8_gate_up", "w8a8_decode_gate_up")):
            return False
        if not all(fp16_linear(getattr(obj, name, None)) for obj, names in
                   ((attn, ("q_proj","k_proj","v_proj","o_proj")),
                    (mlp, ("gate_proj","up_proj","down_proj"))) for name in names):
            return False
    return True
