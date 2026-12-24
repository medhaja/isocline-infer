"""Which attention kernel is fastest on this GPU?

Times the single-pass block-table kernel against versions that walk the real
context length in pieces, on random KV with the server's sizes. No model and
no HTTP: use the winner with --attention-loop in the HTTP and chat benchmarks.
"""
import argparse
import json
import os
from pathlib import Path
import statistics

LAYERS = 24
CASES = ((256, 256), (256, 512), (32, 512))


def inputs(torch, rows, width, blocks=8448, seed=7):
    """q, keys, values, block table and lengths from just over half to full width."""
    g = torch.Generator("cuda").manual_seed(seed)
    k, v = (torch.randn(blocks, 16, 2, 64, device="cuda", generator=g).half() for _ in range(2))
    q = torch.randn(1, 14, rows, 64, device="cuda", generator=g).half() * 2
    table = torch.randperm(blocks, device="cuda", generator=g)[:rows * (width // 16)].view(rows, width // 16)
    lengths = torch.linspace(width // 2 + 1, width, rows, device="cuda").long()
    return q, k, v, table, lengths[torch.randperm(rows, device="cuda", generator=g)]


def exact(torch, q, k, v, table, lengths):
    """FP32 attention without intermediate rounding."""
    k, v = (x[table].flatten(1, 2).float().transpose(1, 2).repeat_interleave(7, 1) for x in (k, v))
    scores = torch.einsum("hrd,rhtd->rht", q[0].float(), k) / 8
    hidden = torch.arange(k.shape[2], device=q.device)[None] >= lengths[:, None]
    p = scores.masked_fill(hidden[:, None], -float("inf")).softmax(-1)
    return torch.einsum("rht,rhtd->hrd", p, v)[None]


def choose(rows):
    """Lowest total time at 256 rows; keep the current kernel unless beaten by 2%."""
    total = {}
    for r in rows:
        if r["rows"] == 256:
            total[r["kernel"]] = total.get(r["kernel"], 0) + r["ms_per_step"]
    best = min(total, key=total.get)
    return best if total[best] < .98 * total["0"] else "0"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--rounds", type=int, default=5)
    a = p.parse_args()
    if a.output.exists() or a.rounds < 1:
        p.error("Fresh --output file and at least one round required")
    import torch
    from benchmarks.run_block_table_gqa import time_graph
    from isocline_infer.kernels.block_table_gqa import LOOP_FLAG, LOOPS, block_table_gqa
    rows = []
    with torch.inference_mode():
        for n, width in CASES:
            data = inputs(torch, n, width)
            want = exact(torch, *data)
            times, errors = {k: [] for k in LOOPS}, {}
            for i in range(a.rounds):
                # Alternate the order so that heating affects all kernels alike.
                for name in list(LOOPS) if i % 2 == 0 else list(reversed(LOOPS)):
                    os.environ[LOOP_FLAG] = name
                    timing, out = time_graph(torch, lambda: block_table_gqa(*data, warps=8), 10)
                    times[name].append(timing["median_ms"] * LAYERS)
                    errors[name] = float((out.float() - want).abs().mean())
            rows += [dict(rows=n, width=width, kernel=name, ms_per_step=statistics.median(times[name]),
                          mean_error=errors[name]) for name in LOOPS]
            data = want = None
            torch.cuda.empty_cache()
    best = choose(rows)
    a.output.write_text(json.dumps(dict(best=best, rows=rows), indent=2))
    show(rows)
    print(f"\nBest: {best}\nSaved to {a.output}")


def show(rows):
    print(f"Attention time for one decode step of {LAYERS} layers\n"
          f"{'requests':>8} {'width':>5} {'kernel':>7} {'ms':>6} {'speed':>6} {'mean error':>10}")
    base = {(r["rows"], r["width"]): r["ms_per_step"] for r in rows if r["kernel"] == "0"}
    for r in rows:
        name = "current" if r["kernel"] == "0" else r["kernel"]
        print(f"{r['rows']:>8} {r['width']:>5} {name:>7} {r['ms_per_step']:>6.2f} "
              f"{base[r['rows'], r['width']] / r['ms_per_step']:>5.2f}x {r['mean_error']:>10.2e}")


if __name__ == "__main__":
    main()
