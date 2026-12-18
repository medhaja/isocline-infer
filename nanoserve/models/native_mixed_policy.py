"""Projection-type precision presets for experiments (not performance claims)."""
from collections import Counter

PROJECTIONS=("self_attn.q_proj","self_attn.k_proj","self_attn.v_proj","self_attn.o_proj",
             "mlp.gate_proj","mlp.up_proj","mlp.down_proj")
PRESETS=("down8","quality550","downfp16")
MODES=("fp16","int8","int4")


def policy_for(name):
    promotions={
        "down8":{"mlp.down_proj":"int8"},
        "quality550":{"self_attn.q_proj":"int8","mlp.up_proj":"int8","mlp.down_proj":"int8"},
        "downfp16":{"mlp.down_proj":"fp16"},
    }
    if name not in promotions:
        raise ValueError(f"Unknown mixed precision policy {name!r}; expected {', '.join(PRESETS)}")
    return {path:promotions[name].get(path,"int4") for path in PROJECTIONS}


def projection_counts(policy, layers):
    if set(policy)!=set(PROJECTIONS) or any(p not in MODES for p in policy.values()):
        raise ValueError("Expected precision for all seven projections")
    if type(layers) is not int or layers<=0:
        raise ValueError("Expected positive layer count")
    counts=Counter(policy.values())
    return {mode:counts[mode]*layers for mode in MODES}
