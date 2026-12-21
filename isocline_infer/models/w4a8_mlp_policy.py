"""Opt-in SM86 dispatch: exact, repeat-qualified real projection shapes."""
GATE={4:("mma",4,1,1),16:("mma",4,1,1)}
DOWN={4:("mma",2,1,8),16:("mma",4,1,8),32:("mma",4,2,8)}
MODES=("off","gate","down","both")
GEOMETRY={"gate_up":(896,9728),"down":(4864,896)}


def select(kind,m,mode,k,n):
    if mode not in MODES or kind not in GEOMETRY:
        raise ValueError("Invalid G32 MLP mode or projection")
    if (k,n)!=GEOMETRY[kind]:
        return None
    if kind=="gate_up" and mode in ("gate","both"):
        return GATE.get(m)
    if kind=="down" and mode in ("down","both"):
        return DOWN.get(m)
    return None


def expected_calls(mode,m):
    return {f"{kind}:{m}" for kind,(k,n) in GEOMETRY.items()
            if select(kind,m,mode,k,n) is not None}
