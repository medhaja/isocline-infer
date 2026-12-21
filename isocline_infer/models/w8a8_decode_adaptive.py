"""Opt-in, graph-stable layer masks by exact projection width.

The map is installed before any executor exists, not on every step. Unlisted
widths take the prior W8A8 route. This experiment is projection-shape scoped;
serving integration must separately guard short prefill and mixed batches.
"""
from isocline_infer.models.w8a8_decode_policy import SMALL_GATE,NATIVE_DOWN
from isocline_infer.models.w8a8_decode_selective import normalize,LAYERS

TILES={"gate_up":SMALL_GATE,"down":NATIVE_DOWN}
WIDTHS=(1,4,16,32)


def normalize_width_plan(plan):
    if not isinstance(plan,dict) or any(type(b) is not int or b not in WIDTHS for b in plan):
        raise ValueError("Expected measured integer widths only")
    out={}
    for b,mask in plan.items():
        mask=normalize(mask)
        # No gate route at C16/32; canonicalize the effective plan.
        out[b]={k:ids if b in TILES[k] else [] for k,ids in mask.items()}
    return out


def activate_width_plan(model,plan):
    from isocline_infer.models.w8a8_decode_model import activate
    plan=normalize_width_plan(plan)
    if len(model.model.layers)!=LAYERS:
        raise ValueError("Unexpected layer count")
    # Clears previous counters and width restrictions. Only between executors.
    activate(model,"off")
    for i,layer in enumerate(model.model.layers):
        for k,mod in (("gate_up",layer.mlp.w8a8_gate_up),("down",layer.mlp.down_proj)):
            cache=mod.w8a8_decode_cache
            cache.selected_widths=frozenset(b for b,mask in plan.items() if i in mask[k])
            cache.mode=("gate" if k=="gate_up" else "down") if cache.selected_widths else "off"
    model.w8a8_decode_mode="width_adaptive"
    return plan


def check_width_calls(state,plan,widths):
    plan=normalize_width_plan(plan)
    layers=state.get("layers",{})
    if state.get("mode")!="width_adaptive" or set(layers)!={str(i) for i in range(LAYERS)}:
        return False
    for i in range(LAYERS):
        expected={f"{k}:{b}" for b in set(widths) if b in plan
                  for k in TILES if i in plan[b][k]}
        c=layers[str(i)]
        if set(c)!=expected or any(type(v) is not int or v<=0 for v in c.values()):
            return False
    return True
