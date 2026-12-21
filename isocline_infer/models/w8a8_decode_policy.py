"""Measured exact SM86 Qwen2.5-0.5B decode projection dispatch."""
SMALL_GATE={1:(16,128,128,4,2),4:(16,128,128,4,2)}
NATIVE_DOWN={1:("vector",2,1,8),4:("mma",4,1,8),16:("mma",4,1,8),32:("mma",2,2,8)}
GEOMETRY={"gate_up":(896,9728),"down":(4864,896)}
MODES=("off","gate","down","both")


def select(kind,m,k,n,mode):
    if mode not in MODES or kind not in GEOMETRY:
        raise ValueError("Invalid W8 decode mode or kind")
    if GEOMETRY[kind]!=(k,n):
        return None
    if kind=="gate_up" and mode in ("gate","both"):
        return SMALL_GATE.get(m)
    if kind=="down" and mode in ("down","both"):
        return NATIVE_DOWN.get(m)
    return None


def expected_calls(mode,m):
    return {f"{kind}:{m}" for kind,(k,n) in GEOMETRY.items() if select(kind,m,k,n,mode) is not None}
