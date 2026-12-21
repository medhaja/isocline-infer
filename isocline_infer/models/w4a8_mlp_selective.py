"""Calibration-ranked, static per-layer G32 projection masks.

No live executor may exist while switching masks. Cache modes remain the
original off/gate/down/both; the aggregate mode just records the experiment.
"""
import math
from isocline_infer.models.w4a8_mlp_policy import GATE,DOWN

LAYERS=24
KINDS=("gate_up","down")


def eligible_pairs(width):
    return [(i,k) for k,t in (("gate_up",GATE),("down",DOWN)) if width in t
            for i in range(LAYERS)]


def normalize_mask(mask,width):
    if width not in (1,4,16,32) or set(mask)!=set(KINDS):
        raise ValueError("Invalid projection mask or width")
    allowed=set(eligible_pairs(width))
    result={}
    for kind in KINDS:
        ids=list(mask[kind])
        if len(ids)!=len(set(ids)) or any(type(i) is not int or (i,kind) not in allowed for i in ids):
            raise ValueError("Unsupported layer/projection in mask")
        result[kind]=sorted(ids)
    return result


def mask_for(pairs,width):
    pairs=list(pairs)
    if any(k not in KINDS for _,k in pairs):
        raise ValueError("Unknown projection")
    return normalize_mask({k:[i for i,kind in pairs if k==kind] for k in KINDS},width)


def rank_pairs(scores,savings,width):
    """Rank actual calibration logit perturbation per estimated time saved.

    Squared relative RMSE approximates additive perturbation energy; weight
    the largest observed error too. This is only a heuristic for interacting
    layers, so combined masks need independent calibration and validation.
    """
    expected=set(eligible_pairs(width))
    if set(scores)!=expected or set(savings)!={k for _,k in expected}:
        raise ValueError("Missing sensitivity or timing evidence")
    rows=[]
    for i,k in expected:
        r=scores[i,k]
        mean_sq=r["mean_squared_relative_rmse"]
        worst=r["max_relative_rmse"]
        gain=savings[k]
        if (not all(math.isfinite(x) for x in (mean_sq,worst,gain))
                or min(mean_sq,worst)<0 or gain<=0):
            raise ValueError("Invalid calibration sensitivity")
        risk=(mean_sq+.25*worst**2)/gain
        rows.append((risk,i,k))
    return [(i,k) for _,i,k in sorted(rows)]


def check_calls(state,mask,width):
    mask=normalize_mask(mask,width)
    by_layer=state.get("layers",{})
    return (state.get("mode")=="selective" and set(by_layer)=={str(i) for i in range(LAYERS)}
            and all(set(c)=={f"{k}:{width}" for k in KINDS if i in mask[k]}
                    and all(type(v) is int and v>0 for v in c.values())
                    for i in range(LAYERS) for c in (by_layer[str(i)],)))


def activate_mask(model,mask,width):
    from isocline_infer.models.w4a8_mlp_model import activate
    mask=normalize_mask(mask,width)
    activate(model,"off")
    for i,layer in enumerate(model.model.layers):
        g=i in mask["gate_up"]
        d=i in mask["down"]
        cache=layer.mlp.w4a8_mlp
        cache.mode="both" if g and d else "gate" if g else "down" if d else "off"
        cache.selected_width=width
    model.w4a8_mlp_mode="selective"
    return mask
