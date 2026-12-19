"""SM86 prototype dispatch based on measured W8A8 preflight, interpolated buckets."""
MODES=("off","head","mlp","combined","smooth_head","smooth_mlp","smooth_combined")
T16=(16,64,64,4,2)
T16W=(16,128,64,4,3)
T32=(32,64,64,4,3)
T64=(64,128,64,4,3)


def select_tile(kind,m):
    if m<=0: return None
    if kind=="head":
        return T16 if m<=16 else T16W if m<=32 else None
    if kind=="gate_up":
        if m<8 or m>4096: return None
        return T16 if m<=16 else T32 if m<128 else T64
    if kind=="down":
        if m<128 or m>4096: return None
        return T32 if m<512 else T64
    raise ValueError(kind)
