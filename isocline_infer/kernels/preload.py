
import os
import time


def preload_cuda_extensions():

    start = time.perf_counter()

    loaded = []

    if os.environ.get(
        "ISOCLINE_INFER_NATIVE_RMSNORM", "0"
    ) == "1":

        from isocline_infer.models.normalization import (
            initialize_native_rmsnorm,
        )

        initialize_native_rmsnorm()

        loaded.append("Native RMSNorm")

    if os.environ.get(
        "ISOCLINE_INFER_FUSED_RESIDUAL_RMSNORM", "0"
    ) == "1":

        from isocline_infer.models.residual_norm import (
            initialize_fused_residual_rmsnorm,
        )

        initialize_fused_residual_rmsnorm()

        loaded.append("Fused residual RMSNorm")

    if os.environ.get(
        "ISOCLINE_INFER_FUSED_SWIGLU", "0"
    ) == "1":

        from isocline_infer.models.swiglu_activation import (
            initialize_fused_swiglu,
        )

        initialize_fused_swiglu()

        loaded.append("Fused SwiGLU")
    if os.environ.get("ISOCLINE_INFER_NATIVE_PAGED_ATTENTION", "0") == "1":

        from isocline_infer.models.native_decode import (
            initialize_native_paged_attention,
        )

        initialize_native_paged_attention()

        loaded.append("Native paged attention V1/V2")
    
    if os.environ.get("ISOCLINE_INFER_NATIVE_PAGED_ATTENTION_D128", "0") == "1":
        from isocline_infer.models.attention_precision import fp32_attention_enabled
        from isocline_infer.models.native_decode import initialize_native_paged_attention_d128
        if not fp32_attention_enabled():
            raise RuntimeError("D128 native attention requires ISOCLINE_INFER_ATTENTION_PRECISION=fp32")
        initialize_native_paged_attention_d128()
        loaded.append("Native paged attention D128 FP32")

    elapsed = time.perf_counter() - start

    print(
        f"[Isocline Infer] Preloaded CUDA extensions: "
        f"{', '.join(loaded) or 'None'}",
        flush=True,
    )

    print(
        f"[Isocline Infer] CUDA extension preload time: "
        f"{elapsed:.3f}s",
        flush=True,
    )

    return loaded
