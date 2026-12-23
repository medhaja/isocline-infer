"""Is a speed setting changing replies because of rounding, or because of a bug?

Part 1 runs identical batches with and without overlap. Same batches mean same
rounding, so every token must match; any difference is a bug.

Part 2 runs a workload with requests coming and going, where batches differ and
rounding may change replies. Each reply is then scored one token at a time by
plain FP16. Rounding only swaps near-equal choices. A bug, such as a wrong
input token or damaged KV, produces tokens plain FP16 finds clearly unlikely.

No HTTP. Greedy decoding on this repo's docs, or --text-file.
"""
import argparse
import gc
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace

from benchmarks.run_linux_fp16_comparison import ROOT, configure_linux_threading

ROWS, PROMPT, CAP = 256, 128, 128
CLEARLY_WORSE = 2.  # Logits below the best choice: about 7x less likely.


def make_work(ids, count, same_start):
    """Distinct prompts from real text with varied reply lengths."""
    step = max(1, (len(ids) - PROMPT) // count)
    if len(ids) < PROMPT + count:
        raise ValueError("Pass a longer --text-file")
    lengths = (64, 80, 96, 112, 128) if same_start else (48, 72, 96, 128)
    return [(ids[i * step:i * step + PROMPT], lengths[i % len(lengths)]) for i in range(count)]


def generate(executor, work, overlapped, *, rows=ROWS, budget=2048):
    from isocline_infer.engine import overlap
    from isocline_infer.engine.request import InferenceRequest
    from isocline_infer.engine.scheduler import ContinuousBatchingScheduler
    from isocline_infer.engine.scheduler_config import SchedulerConfig
    os.environ[overlap.FLAG] = str(int(overlapped))
    scheduler = ContinuousBatchingScheduler(
        executor, SimpleNamespace(stop_token_ids=set()),
        SchedulerConfig(max_running_requests=rows, max_batched_tokens=budget, prefill_chunk_size=128,
                        enable_prefix_cache=False))
    for i, (prompt, limit) in enumerate(work):
        scheduler.submit(InferenceRequest(str(i), list(prompt), max_new_tokens=limit, ignore_eos=True))
    start = time.perf_counter()
    done = scheduler.run_until_complete()
    seconds = time.perf_counter() - start
    executor.cache.allocator.check_invariants()
    if executor.cache.requests or scheduler.total_preemptions:
        raise RuntimeError("Leaked or preempted requests")
    return [done[str(i)].output_tokens for i in range(len(work))], sum(n for _, n in work) / seconds


def score(torch, model, work, replies):
    """How far each reply token is from plain FP16's own choice, in logits."""
    device = next(model.parameters()).device
    shortfalls = []
    for (prompt, _), reply in zip(work, replies):
        ids = torch.tensor([list(prompt) + reply[:-1]], device=device)
        logits = model(ids)[0, len(prompt) - 1:].float()
        chosen = logits.gather(1, torch.tensor(reply, device=device)[:, None])[:, 0]
        shortfalls.append((logits.amax(-1) - chosen).cpu())
    gap = torch.cat(shortfalls)
    if not bool(torch.isfinite(gap).all()):
        raise RuntimeError("Nonfinite reference logits")
    return dict(tokens=gap.numel(), top_choice=float((gap == 0).float().mean()), mean_shortfall=float(gap.mean()),
                clearly_worse=int((gap > CLEARLY_WORSE).sum()), worst=float(gap.max()))


def compare(a, b):
    """(identical replies, share of tokens before the first difference)."""
    same = sum(x == y for x, y in zip(a, b))
    kept = sum(next((i for i, (p, q) in enumerate(zip(x, y)) if p != q), len(x)) for x, y in zip(a, b))
    return same / len(a), kept / sum(map(len, a))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-path", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--text-file", type=Path)
    p.add_argument("--requests", type=int, default=512)
    a = p.parse_args()
    if a.output.exists() or a.requests < ROWS:
        p.error("Fresh --output file and at least 256 requests required")
    configure_linux_threading()
    from benchmarks.run_linux_high_concurrency_http import geometry, isocline_overrides
    from run_isocline_infer_v2 import clean_environment, plan
    g = geometry(ROWS, PROMPT, CAP)
    settings = plan("small-fp16", model_path=a.model_path)["environment"]
    settings.update(isocline_overrides("isocline_complete", g))
    env = clean_environment(os.environ, settings)
    os.environ.clear()
    os.environ.update(env)

    import torch
    from transformers import AutoTokenizer
    from benchmarks.profile_linux_smooth_w8a8 import load_profile_model
    from isocline_infer.engine.batch_executor import BatchedModelExecutor
    from isocline_infer.kernels.preload import preload_cuda_extensions
    from isocline_infer.models import fp16_accumulation, int8_gate_up
    from isocline_infer.models.weight_loader import load_model
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = load_profile_model(torch, load_model, a.model_path)
    preload_cuda_extensions()
    tokenizer = AutoTokenizer.from_pretrained(str(a.model_path), local_files_only=True)
    files = [a.text_file] if a.text_file else sorted(ROOT.glob("*.md")) + sorted((ROOT / "docs").rglob("*.md"))
    ids = tokenizer.encode("\n\n".join(f.read_text(encoding="utf-8", errors="replace") for f in files),
                           add_special_tokens=False)
    fixed, turnover = make_work(ids, ROWS, True), make_work(ids, a.requests, False)
    result = dict(model=str(a.model_path), same_batches={}, settings={})
    replies = {}

    def session(name, run):
        executor = BatchedModelExecutor(model, num_blocks=g["blocks"], block_size=16)
        if not executor.block_table_decode or executor.decode_graphs is None:
            raise RuntimeError("Expected the fast serving path")
        try:
            generate(executor, turnover[:ROWS], False)  # Capture graphs first.
            run(executor)
        finally:
            del executor
            gc.collect()
            torch.cuda.empty_cache()
        print(f"{name}: done", flush=True)

    def both(name):
        def run(executor):
            for overlapped in (False, True):
                out, tps = generate(executor, turnover, overlapped)
                replies[name, overlapped] = out
                result["settings"][f"{name}, {'overlap' if overlapped else 'normal'}"] = dict(tps=tps)
        return run

    def identical_batches(executor):
        generate(executor, fixed, False)  # Capture any remaining graphs.
        first, _ = generate(executor, fixed, False)
        for label, overlapped in (("normal again", False), ("overlap", True), ("overlap again", True)):
            out, _ = generate(executor, fixed, overlapped)
            result["same_batches"][label] = compare(first, out)

    int8_gate_up.install(model, a.model_path)
    fp16_accumulation.install(model, "all")
    session("Part 1, identical batches", identical_batches)
    session("Part 2, INT8 + FP16 accumulation", both("INT8 + FP16 accumulation"))
    fp16_accumulation.remove(model)
    session("Part 2, INT8 only", both("INT8 only"))
    int8_gate_up.remove(model)
    session("Part 2, plain FP16", both("plain FP16"))
    with torch.inference_mode():
        for (name, overlapped), out in replies.items():
            key = f"{name}, {'overlap' if overlapped else 'normal'}"
            result["settings"][key].update(score(torch, model, turnover, out),
                                           same_as_normal=compare(replies[name, False], out)[0])
    a.output.write_text(json.dumps(result, indent=2))

    print("\nPart 1. Identical batches: every reply must match the first normal run")
    for label, (same, kept) in result["same_batches"].items():
        print(f"  {label:>13}: {same:7.1%} identical replies, {kept:7.1%} of tokens before any difference")
    print("\nPart 2. Requests coming and going, scored by plain FP16")
    print(f"  {'setting':>33} {'tok/s':>6} {'top choice':>10} {'shortfall':>9} {'clearly worse':>13} {'worst':>6} {'same as normal':>14}")
    for key, r in result["settings"].items():
        print(f"  {key:>33} {r['tps']:>6.0f} {r['top_choice']:>10.2%} {r['mean_shortfall']:>9.4f} "
              f"{r['clearly_worse']:>6} of {r['tokens']} {r['worst']:>6.2f} {r['same_as_normal']:>14.1%}")
    ok = all(same == 1 for same, _ in result["same_batches"].values())
    print("\n" + ("PASS: overlap gives exactly the same tokens on identical batches" if ok else
                  "FAIL: replies differ on identical batches"))
    print(f"Saved to {a.output}")


if __name__ == "__main__":
    main()
