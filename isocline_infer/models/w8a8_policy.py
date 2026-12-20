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


# Measured on SM86 with smoothed Qwen2.5-0.5B gate/up. Do not extrapolate
# eager-prefill wins to 2048 (slower) or unmeasured mixed-batch geometries.
FUSED_GATE_UP_TILES = {
    16: (16,64,64,4,2),
    32: (16,128,64,4,2),
    64: (32,64,64,4,3),
    128: (64,64,64,4,3),
    256: (64,64,64,4,3),
    512: (64,64,64,4,3),
    1024: (64,64,64,4,3),
    4096: (64,64,64,4,3),
}


def select_fused_gate_up_tile(m):
    return FUSED_GATE_UP_TILES.get(m)


# Exact winners from real_w8a8_gemm_20261220_183015 (SM86, CUDA 12.6,
# smoothed Qwen2.5-0.5B, two stable bracketed sweeps). No extrapolation.
TUNED_GEMM_FLAG="ISOCLINE_INFER_W8A8_TUNED_GEMM"
TUNED_GEMM_TILES={
    ("head",1):(16,128,128,4,2),
    ("head",16):(16,128,128,4,2),
    ("head",32):(32,128,128,4,2),
    ("gate_up",32):(32,64,128,4,2),
}
TUNED_GEMM_GEOMETRY={"head":(896,151936),"gate_up":(896,9728)}


def tuning_enabled(value):
    if value not in ("0","1"):
        raise ValueError(f"{TUNED_GEMM_FLAG} must be 0 or 1")
    return value=="1"


def select_tuned_tile(kind,m,k,n,*,enabled,smoothed):
    if not enabled or not smoothed or TUNED_GEMM_GEOMETRY.get(kind)!=(k,n):
        return None
    return TUNED_GEMM_TILES.get((kind,m))
