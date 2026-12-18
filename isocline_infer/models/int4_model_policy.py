"""Model-only dispatch fallback; V4 exact-shape profile remains unchanged."""

def select_model_backend(profile, k, n, m, group_size, bias, aligned=True):
    if group_size != profile.group_size:
        raise ValueError("INT4 group size must match the dispatch profile")
    if m < 0 or k <= 0 or n <= 0:
        raise ValueError("Invalid INT4 projection shape")
    if not aligned:
        return "v1"
    exact = profile.entries.get((k,n,m,bias))
    if exact is not None:
        return exact
    # Deliberate unbenchmarked fallback policy, not a measured optimum.
    # Keep GEMV for small decode, occupancy-based Split-K for moderate
    # batches, and single-plane GEMM for large prefill (bounded scratch).
    if m <= 2:
        return "v1"
    if m <= 64:
        return "v3_auto"
    return "v2"
