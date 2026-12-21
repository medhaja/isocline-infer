"""Static layer plan shared by all measured W8A8 decode widths.

Small gate/up runs at M=1/4; a common down mask runs at M=1/4/16/32.
Unmeasured widths and prefill preserve the original shape-based routes.
Only activate or reset between executors, never under live graphs.
"""
import math
from isocline_infer.models.w8a8_decode_policy import SMALL_GATE,NATIVE_DOWN

LAYERS=24


def normalize(plan):
    if set(plan)!={"gate_up","down"}:
        raise ValueError("Expected gate_up and down layer lists")
    out={}
    for kind in ("gate_up","down"):
        ids=list(plan[kind])
        if any(type(i) is not int or not 0<=i<LAYERS for i in ids) or len(set(ids))!=len(ids):
            raise ValueError("Invalid or duplicated layer")
        out[kind]=sorted(ids)
    return out


def activate_plan(model,plan):
    from isocline_infer.models.w8a8_decode_model import activate
    plan=normalize(plan)
    activate(model,"off")
    for i,layer in enumerate(model.model.layers):
        g=layer.mlp.w8a8_gate_up.w8a8_decode_cache
        d=layer.mlp.down_proj.w8a8_decode_cache
        g.mode="gate" if i in plan["gate_up"] else "off"
        d.mode="down" if i in plan["down"] else "off"
    model.w8a8_decode_mode="selective"
    return plan


def check_calls(state,plan,widths):
    plan=normalize(plan)
    widths=set(widths)
    layers=state.get("layers",{})
    if state.get("mode")!="selective" or set(layers)!={str(i) for i in range(LAYERS)}:
        return False
    for i in range(LAYERS):
        expected={f"{k}:{m}" for k,tiles in (("gate_up",SMALL_GATE),("down",NATIVE_DOWN))
                  if i in plan[k] for m in widths if m in tiles}
        c=layers[str(i)]
        if set(c)!=expected or any(type(v) is not int or v<=0 for v in c.values()):
            return False
    return True


def rank_layers(scores):
    """Worst measured logit perturbation energy across C16/C32.

    All down projections have identical shape and comparable cost. Score
    uses calibration only; combined masks are tested before freezing.
    """
    if set(scores)!={16,32} or any(set(s)!=set(range(LAYERS)) for s in scores.values()):
        raise ValueError("Incomplete sensitivity sweep")
    def risk(i):
        vals=[]
        for b in (16,32):
            s=scores[b][i]
            e,w=s["mean_squared_relative_rmse"],s["max_relative_rmse"]
            if not all(math.isfinite(v) and v>=0 for v in (e,w)):
                raise ValueError("Nonfinite sensitivity")
            vals.append(e+.25*w*w)
        return max(vals)
    return sorted(range(LAYERS),key=lambda i:(risk(i),i))
