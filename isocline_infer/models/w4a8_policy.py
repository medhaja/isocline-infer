"""Measured SM86 Qwen2.5-0.5B G64 native W4A8 experimental dispatch."""
MODES=("off","head","gate","head_gate")
GEOMETRY={"head":(896,151936),"gate_up":(896,9728)}
# Exact measured sizes only. Head M32 is provisional until the V1 recheck.
TILES={("head",1):(4,2),("head",16):(4,1),
       ("head",32):(4,2,2),("gate_up",32):(4,1,2)}


def select_native_variant(kind,m,k,n,mode):
    if mode not in MODES:
        raise ValueError("Unsupported experimental W4A8 mode")
    if GEOMETRY.get(kind)!=(k,n):
        return None
    if kind=="head" and mode not in ("head","head_gate"):
        return None
    if kind=="gate_up" and mode not in ("gate","head_gate"):
        return None
    return TILES.get((kind,m))


def expected_shapes(mode,width):
    if mode not in MODES or width not in (1,4,16,32):
        raise ValueError("Unsupported W4A8 qualification layout")
    return {f"{kind}:{width}" for kind,(k,n) in GEOMETRY.items()
            if select_native_variant(kind,width,k,n,mode) is not None}


# Full-power, repeat-qualified G32 LM-head winners. Other widths retain W8A8.
G32_TILES={1:("vector",4,1,1),16:("mma",8,1,1),32:("mma",8,1,2)}


def select_g32_variant(kind,m,k,n,mode):
    if mode not in MODES:
        raise ValueError("Unsupported experimental W4A8 mode")
    if kind!="head" or GEOMETRY["head"]!=(k,n) or mode!="head":
        return None
    return G32_TILES.get(m)
