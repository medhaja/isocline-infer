"""Compare same-format INT4 scale selection methods on a small text smoke test."""
import argparse
import gc
import json
import os
import time

import torch

from benchmarks.check_mixed_precision import evaluate, metrics, policy, HOLDOUT
from isocline_infer.models.int4_calibration import collect_input_moments, convert_calibrated_model
from isocline_infer.models.int4_quantization import Int4Linear

# Separate, hand-written examples; no claim of benchmark dataset coverage.
CALIBRATION = [
    "The engineer examined the logs to understand why the service had stopped responding.",
    "A neural network learns patterns from examples by adjusting the values of its parameters.",
    "Computers use binary digits to represent numbers, text, pictures and instructions.",
    "During the summer, the river became shallow because there had been very little rain.",
    "The library contains books about mathematics, history, science and art.",
    "After opening the file, the program reads each line and stores the results in a list.",
    "A chef measures ingredients before preparing a meal for several guests.",
    "In a distributed system, machines communicate through messages sent across a network.",
    "The teacher asked the students to explain their reasoning instead of only giving an answer.",
    "Electricity flows through a closed circuit when there is a difference in voltage.",
    "The bird built a nest in the branches of a tree near the garden.",
    "A queue processes incoming items in the order in which they were added.",
    "The museum displays ancient pottery, coins and sculptures from several regions.",
    "If a variable is defined inside a function, its name usually has local scope.",
    "A database transaction groups changes so that they can be committed together.",
    "The scientist repeated the experiment to see whether the results were reproducible.",
    "Clouds form when water vapor cools and condenses into tiny droplets.",
    "To find the average, add the values and divide by the number of values.",
    "The train was delayed because maintenance work was taking place on the railway.",
    "The operating system manages memory, devices, processes and access to files.",
    "An efficient algorithm avoids unnecessary computation and uses memory carefully.",
    "The children watched the sunset from the balcony of their home.",
    "A function that calls itself must have a condition that terminates the recursion.",
    "The small grocery shop sells fresh vegetables, grains, spices and dairy products.",
]
FRESH_EVAL = [
    "When the alarm sounded, the operator checked the pressure gauge and closed the valve.",
    "The hash table maps keys to storage locations using a deterministic hash function.",
    "A telescope collects light from distant objects so that astronomers can study them.",
    "The committee reviewed the proposal and asked for more detailed cost estimates.",
    "In a transformer, attention combines information from multiple token positions.",
    "Twenty four divided by six equals four.",
    "The musician tuned the instrument before walking onto the stage.",
    "A memory leak occurs when unused allocations remain reachable or are never released.",
    "The coastal village received heavy rainfall during the monsoon season.",
    "To sort a list of strings alphabetically, compare their characters from left to right.",
]


def emit(obj):
    print(json.dumps(obj, allow_nan=False), flush=True)


@torch.inference_mode()
def calibrated_run(path, group, mode, calibration_ids, eval_ids):
    from isocline_infer.models.weight_loader import load_model
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    model = load_model(path, device="cuda", dtype=torch.float16, weight_quantization="fp16")
    torch.cuda.synchronize()
    t = time.perf_counter()
    moments = None
    if mode == "activation_weighted":
        inputs = (torch.tensor([s], dtype=torch.long, device="cuda") for s in calibration_ids)
        moments = collect_input_moments(model, inputs)
    torch.cuda.synchronize()
    calibration_s = time.perf_counter() - t
    t = time.perf_counter()
    count = convert_calibrated_model(model, moments, group)
    del moments
    torch.cuda.synchronize()
    quantization_s = time.perf_counter() - t
    assert count == 7 * len(model.model.layers)
    assert sum(isinstance(m, Int4Linear) for m in model.modules()) == count
    if model.config.tie_word_embeddings:
        assert model.lm_head.weight is model.model.embed_tokens.weight
    stats = {"persistent_mib": (torch.cuda.memory_allocated() - base) / 2**20,
             "load_peak_mib": (torch.cuda.max_memory_allocated() - base) / 2**20,
             "counts": {"int4": count, "int8": 0, "fp16": 0},
             "calibration_seconds": calibration_s, "conversion_seconds": quantization_s}
    out = []
    for s in eval_ids:
        x = torch.tensor([s], dtype=torch.long, device="cuda")
        logits = model(x).float().cpu()
        assert torch.isfinite(logits).all()
        out.append(logits)
        del x, logits
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return out, stats


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-path", default=None)
    p.add_argument("--group-size", type=int, choices=[32, 64, 128], default=64)
    a = p.parse_args()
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
    cal = [list(tokenizer.encode(s)) for s in CALIBRATION]
    prior = [list(tokenizer.encode(s)) for s in HOLDOUT]
    fresh = [list(tokenizer.encode(s)) for s in FRESH_EVAL]
    ids = prior + fresh
    assert all(len(t) > 1 for t in cal + ids)
    emit({"stage": "settings", "group_size": a.group_size,
          "calibration_prompts": len(cal), "calibration_tokens": sum(map(len, cal)),
          "fresh_evaluation_prompts": len(fresh), "prior_evaluation_prompts": len(prior)})
    ref, fp_stats = evaluate(a.model_path, policy(mode="fp16"), a.group_size, ids)
    n = len(prior)
    for mode in ("fp16", "int8", "maxabs_int4", "mse_int4", "activation_weighted"):
        if mode == "fp16":
            out, stats = ref, fp_stats
        elif mode in ("int8", "maxabs_int4"):
            out, stats = evaluate(a.model_path, policy(mode="int8" if mode == "int8" else "int4"), a.group_size, ids)
        else:
            out, stats = calibrated_run(a.model_path, a.group_size, mode, cal, ids)
        emit({"stage": "result", "mode": mode, **stats,
              "prior_evaluation": metrics(ref[:n], out[:n], prior),
              "fresh_evaluation": metrics(ref[n:], out[n:], fresh)})
        del out
    print("CALIBRATED INT4 EXPERIMENT COMPLETED", flush=True)


if __name__ == "__main__":
    main()
