"""Projection sensitivity and candidate selection; no serving modifications."""
import argparse
import gc
import json
import math
import os

import torch
import torch.nn.functional as F

from benchmarks.check_int4_model import PROMPTS, compare
from isocline_infer.models.mixed_quantization import PROJECTIONS, quantize_mixed_model

HOLDOUT = [
    "A bicycle has two wheels and is powered by pedals.",
    "The moon reflects sunlight and orbits the Earth.",
    "A Python dictionary associates keys with values.",
    "The train arrived at the station before sunset.",
    "Water freezes at zero degrees Celsius under ordinary pressure.",
    "A GPU can execute many operations in parallel.",
    "The farmer planted seeds before the rainy season.",
    "To calculate the area of a rectangle multiply its length by its width.",
]


def policy(promoted=(), mode="int4"):
    return {p: ("int8" if p in promoted else mode) for p in PROJECTIONS}


def emit(record):
    print(json.dumps(record, allow_nan=False), flush=True)


@torch.inference_mode()
def evaluate(path, pol, group, ids):
    from isocline_infer.models.weight_loader import load_model
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    model = load_model(path, device="cuda", dtype=torch.float16, weight_quantization="fp16")
    report = quantize_mixed_model(model, pol, group)
    if model.config.tie_word_embeddings:
        assert model.lm_head.weight is model.model.embed_tokens.weight
    torch.cuda.synchronize()
    mem = (torch.cuda.memory_allocated() - base) / 2**20
    peak = (torch.cuda.max_memory_allocated() - base) / 2**20
    results = []
    for tokens in ids:
        x = torch.tensor([tokens], device="cuda", dtype=torch.long)
        logits = model(x)
        cpu = logits.float().cpu()
        assert torch.isfinite(cpu).all()
        results.append(cpu)
        del x, logits
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return results, {"persistent_mib": mem, "load_peak_mib": peak,
                     "counts": report.counts,
                     "projection_storage_mib": report.stored_bytes / 2**20}


def metrics(ref, actual, ids):
    result = compare(ref, actual, ids)
    # KL(P_FP16 || P_candidate) across every sequence position; token-weighted.
    total = 0.0
    positions = 0
    for r, a in zip(ref, actual):
        logp = F.log_softmax(r, dim=-1)
        logq = F.log_softmax(a, dim=-1)
        total += (logp.exp() * (logp - logq)).sum(dtype=torch.float64).item()
        positions += r.shape[0] * r.shape[1]
    result["mean_kl_fp16_to_candidate"] = max(0.0, total / positions)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-path", default=None)
    p.add_argument("--group-size", type=int, choices=[32, 64, 128], default=64)
    p.add_argument("--budget-mib", type=float, default=550.0,
                   help="Maximum persistent model MiB for candidate selection")
    a = p.parse_args()
    if not math.isfinite(a.budget_mib) or a.budget_mib <= 0:
        p.error("--budget-mib must be positive and finite")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    for flag in ("ISOCLINE_INFER_NATIVE_RMSNORM", "ISOCLINE_INFER_FUSED_RESIDUAL_RMSNORM",
                 "ISOCLINE_INFER_FUSED_SWIGLU", "ISOCLINE_INFER_NATIVE_PAGED_ATTENTION"):
        os.environ[flag] = "0"
    os.environ["ISOCLINE_INFER_INT8_BACKEND"] = "reference"
    if a.model_path is None:
        from isocline_infer.server.config import ServerConfig
        a.model_path = ServerConfig().model_path
    from isocline_infer.models.tokenizer import Tokenizer
    tokenizer = Tokenizer(a.model_path)
    cal = [list(tokenizer.encode(t)) for t in PROMPTS]
    hold = [list(tokenizer.encode(t)) for t in HOLDOUT]
    assert all(len(t) > 1 for t in cal + hold)
    emit({"stage": "settings", "group_size": a.group_size,
          "budget_mib": a.budget_mib, "calibration_prompts": len(cal),
          "holdout_prompts": len(hold), "backend": "reference"})
    ref, fp_stats = evaluate(a.model_path, policy(mode="fp16"), a.group_size, cal + hold)
    n = len(cal)
    for mode in ("fp16", "int8", "int4"):
        if mode == "fp16":
            out, stats = ref, fp_stats
        else:
            out, stats = evaluate(a.model_path, policy(mode=mode), a.group_size, cal + hold)
        record = {"stage": "baseline", "mode": mode, **stats,
                  "calibration": metrics(ref[:n], out[:n], cal),
                  "holdout": metrics(ref[n:], out[n:], hold)}
        emit(record)
        if mode == "int4":
            base = {"promoted": [], **stats, **record["calibration"]}
        del out

    def trial(promoted, stage):
        out, stats = evaluate(a.model_path, policy(promoted), a.group_size, cal)
        record = {"promoted": list(promoted), **stats, **metrics(ref[:n], out, cal)}
        emit({"stage": stage, **record})
        return record

    # First measure the individual effects. Rank positive improvements by KL
    # benefit per added MiB. Then measure cumulative prefixes to account for
    # interactions instead of assuming individual improvements are additive.
    singles = [trial([name], "single_promotion") for name in PROJECTIONS]
    key = "mean_kl_fp16_to_candidate"

    def efficiency(row):
        gain = base[key] - row[key]
        cost = row["persistent_mib"] - base["persistent_mib"]
        return gain / max(cost, 1e-6)

    ranked = sorted((row for row in singles if row[key] < base[key]), key=efficiency, reverse=True)
    order = [row["promoted"][0] for row in ranked]
    emit({"stage": "promotion_order", "order": order})
    candidates = [base, *singles]
    for size in range(2, min(len(order), len(PROJECTIONS) - 1) + 1):
        candidates.append(trial(order[:size], "cumulative_promotion"))
    feasible = [row for row in candidates if row["persistent_mib"] <= a.budget_mib]
    if not feasible:
        emit({"stage": "selection", "status": "no_candidate_within_budget"})
        return
    chosen = min(feasible, key=lambda row: (row[key], row["persistent_mib"]))
    selected_policy = policy(chosen["promoted"])
    emit({"stage": "selection", "policy": selected_policy, **chosen})
    out, stats = evaluate(a.model_path, selected_policy, a.group_size, hold)
    emit({"stage": "selected_holdout", "policy": selected_policy, **stats,
          **metrics(ref[n:], out, hold)})
    print("MIXED PRECISION EXPERIMENT COMPLETED", flush=True)


if __name__ == "__main__":
    main()
