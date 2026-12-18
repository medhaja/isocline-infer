"""Real-checkpoint correctness/allocated-memory smoke test; not a TPS benchmark."""
import argparse
import gc
import json

import torch
from torch.nn import functional as F

from isocline_infer.models.quantization import Int8Linear


def run(path, mode):
    from isocline_infer.models.weight_loader import load_model
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    model = load_model(path, device="cuda", dtype=torch.float16, weight_quantization=mode)
    torch.cuda.synchronize()
    allocated = torch.cuda.memory_allocated() - baseline
    load_peak = torch.cuda.max_memory_allocated() - baseline
    quantized = sum(isinstance(m, Int8Linear) for m in model.modules())
    expected = 7 * len(model.model.layers) if mode == "int8" else 0
    assert quantized == expected
    if model.config.tie_word_embeddings:
        assert model.lm_head.weight is model.model.embed_tokens.weight
    # Same deterministic token IDs for both modes; not a language quality suite.
    rng = torch.Generator(device="cpu").manual_seed(1234)
    ids = torch.randint(0, model.config.vocab_size, (2, 16), generator=rng).cuda()
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        logits = model(ids)
        torch.cuda.synchronize()
        forward_peak = torch.cuda.max_memory_allocated() - baseline
        result = logits.float().cpu()
    assert torch.isfinite(result).all(), f"Nonfinite logits in {mode}"
    report = {
        "mode": mode, "quantized_layers": quantized,
        "persistent_allocated_delta_mib": allocated / 2**20,
        "load_peak_delta_mib": load_peak / 2**20,
        "forward_peak_delta_mib": forward_peak / 2**20,
        "logit_shape": list(result.shape),
    }
    print(json.dumps(report, indent=2), flush=True)
    del logits, ids, model
    gc.collect()
    torch.cuda.empty_cache()
    return result, report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", default=None)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for the real-checkpoint smoke test")
    path = args.model_path
    if path is None:
        from isocline_infer.server.config import ServerConfig
        path = ServerConfig().model_path
    # Keep custom JIT extension loading out of this standalone correctness check.
    # Both modes use the same ordinary Qwen forward path.
    import os
    for flag in ("ISOCLINE_INFER_NATIVE_RMSNORM", "ISOCLINE_INFER_FUSED_RESIDUAL_RMSNORM",
                 "ISOCLINE_INFER_FUSED_SWIGLU", "ISOCLINE_INFER_NATIVE_PAGED_ATTENTION"):
        os.environ[flag] = "0"
    fp, base = run(path, "fp16")
    q, quant = run(path, "int8")
    diff = q - fp
    ref_logp = F.log_softmax(fp, dim=-1)
    q_logp = F.log_softmax(q, dim=-1)
    print(json.dumps({
        "persistent_allocated_savings_mib": base["persistent_allocated_delta_mib"] - quant["persistent_allocated_delta_mib"],
        "mean_absolute_logit_error": diff.abs().mean().item(),
        "relative_logit_rmse": (diff.square().mean().sqrt() / fp.square().mean().sqrt().clamp_min(1e-12)).item(),
        "mean_logit_cosine": F.cosine_similarity(fp, q, dim=-1).mean().item(),
        "top1_agreement": (fp.argmax(-1) == q.argmax(-1)).float().mean().item(),
        "mean_kl_fp16_to_int8": (ref_logp.exp() * (ref_logp - q_logp)).sum(-1).mean().item(),
        "note": "Smoke test on fixed random token IDs; not a model quality benchmark.",
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
