"""How fast is mixed chat, where every request has its own length?

The HTTP benchmark gives all requests one prompt and reply length. Real users
differ, and before ISOCLINE_INFER_BLOCK_TABLE_ANY_LENGTHS most of their steps
left the fast path. This runs the same mixed requests with that setting on,
off and on again, for several numbers of simultaneous users. Every reply is
then scored one token at a time by plain FP16, as in run_linux_reply_check.

No HTTP. Greedy decoding on this repo's docs, or --text-file.
"""
import argparse
import gc
import json
import os
from pathlib import Path
import random
from types import SimpleNamespace

from benchmarks.run_linux_fp16_comparison import ROOT, configure_linux_threading
from benchmarks.run_linux_reply_check import generate, score

LIMIT = 512  # Prompt plus reply.
REQUESTS = {10: 40, 50: 150, 256: 512}


def chat_work(ids, count, seed=11):
    """Mostly short messages and replies, with a tail of long ones."""
    rng = random.Random(seed)
    if len(ids) <= 2 * LIMIT:
        raise ValueError("Pass a longer --text-file")
    work = []
    for _ in range(count):
        prompt = min(300, max(20, int(rng.lognormvariate(4.3, .7))))
        reply = min(LIMIT - prompt, max(8, int(rng.lognormvariate(4.8, .7))))
        start = rng.randrange(len(ids) - prompt)
        work.append((ids[start:start + prompt], reply))
    return work


def measure(executor, work, users, any_lengths):
    from isocline_infer.models.block_table_decode import ANY_LENGTHS_FLAG
    os.environ[ANY_LENGTHS_FLAG] = str(int(any_lengths))
    graphs = executor.decode_graphs
    steps, replays, refused = executor.forward_calls, graphs.replays, sum(graphs.registry_misses.values())
    replies, tps = generate(executor, work, True, rows=users)
    return replies, dict(tps=tps, steps=executor.forward_calls - steps, graph_steps=graphs.replays - replays,
                         refused=sum(graphs.registry_misses.values()) - refused)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-path", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--users", type=int, nargs="+", default=list(REQUESTS))
    p.add_argument("--text-file", type=Path)
    p.add_argument("--attention-loop", default="64x4", help="As in small-fast; see run_linux_attention_loop")
    p.add_argument("--skip-off", action="store_true", help="One run per user count, any lengths on")
    a = p.parse_args()
    if a.output.exists() or not all(1 <= n <= 256 for n in a.users):
        p.error("Fresh --output file and 1 to 256 users required")
    configure_linux_threading()
    from benchmarks.run_linux_high_concurrency_http import isocline_overrides
    from run_isocline_infer_v2 import FAST_CONFIG, clean_environment, plan
    settings = plan("small-fp16", model_path=a.model_path)["environment"]
    settings.update(isocline_overrides("isocline_complete", None))
    settings["ISOCLINE_INFER_BLOCK_GQA_LOOP"] = a.attention_loop
    env = clean_environment(os.environ, settings)
    os.environ.clear()
    os.environ.update(env)

    import torch
    from transformers import AutoTokenizer
    from benchmarks.profile_linux_smooth_w8a8 import load_profile_model
    from isocline_infer.engine import warmup
    from isocline_infer.engine.batch_executor import BatchedModelExecutor
    from isocline_infer.engine.scheduler import ContinuousBatchingScheduler
    from isocline_infer.engine.scheduler_config import SchedulerConfig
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
    int8_gate_up.install(model, a.model_path)
    fp16_accumulation.install(model, "all")
    executor = BatchedModelExecutor(model, num_blocks=FAST_CONFIG["num_blocks"], block_size=16)
    if not executor.block_table_decode or executor.decode_graphs is None:
        raise RuntimeError("Expected the fast serving path")
    warmup.run(executor, SimpleNamespace(stop_token_ids=set()),
               SchedulerConfig(max_running_requests=256, max_batched_tokens=FAST_CONFIG["max_batched_tokens"],
                               prefill_chunk_size=128, enable_prefix_cache=False), ContinuousBatchingScheduler)
    rows, replies = [], []
    for users in a.users:
        work = chat_work(ids, REQUESTS.get(users, max(40, 2 * users)))
        for any_lengths in (True,) if a.skip_off else (True, False, True):
            print(f"{users} users, any lengths {'on' if any_lengths else 'off'}...", flush=True)
            out, row = measure(executor, work, users, any_lengths)
            rows.append(dict(users=users, any_lengths=any_lengths, **row))
            replies.append((work, out))
    del executor
    gc.collect()
    torch.cuda.empty_cache()
    print("Scoring the replies with plain FP16...", flush=True)
    fp16_accumulation.remove(model)
    int8_gate_up.remove(model)
    with torch.inference_mode():
        for row, (work, out) in zip(rows, replies):
            row.update(score(torch, model, work, out))
    a.output.write_text(json.dumps(rows, indent=2))
    show(rows)
    print(f"Saved to {a.output}")


def show(rows):
    print(f"\n{'users':>5} {'any lengths':>11} {'tok/s':>7} {'steps':>6} {'with a graph':>12} {'refused':>7} "
          f"{'top choice':>10} {'clearly worse':>16}")
    for r in rows:
        print(f"{r['users']:>5} {'on' if r['any_lengths'] else 'off':>11} {r['tps']:>7.0f} {r['steps']:>6} "
              f"{r['graph_steps'] / r['steps']:>12.0%} {r['refused']:>7} {r['top_choice']:>10.2%} "
              f"{r['clearly_worse']:>5} of {r['tokens']}")


if __name__ == "__main__":
    main()
