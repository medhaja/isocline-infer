"""FP16-accumulation ablation: decode speed and held-out quality per projection set.

Speed uses the existing direct-graph decode harness: fixed teacher tokens, two
reversed orders. Quality compares next-token loss, KL and top-1 on real text,
in full-sequence forwards, against the same model with the flag off. This is
decode-executor speed, not HTTP throughput, and not a task-quality evaluation.
"""
import argparse
from contextlib import contextmanager
import gc
import json
import math
import os
from pathlib import Path
import subprocess

from benchmarks.benchmark_cross_engine import save
from benchmarks.run_linux_fp16_comparison import ROOT, configure_linux_threading
from benchmarks.run_linux_direct_block_ablation import parse_cases

MODES = ("gate_up", "attention", "head", "all")
# INT8 tensor-core gate/up (existing smoothed W8A8 kernel, calibrated on its
# own fixture). The second also uses FP16 accumulation in every other layer.
INT8_MODES = ("int8_gate", "int8_gate_all")
INT8_ROWS = (128, 256)
# Fixed before measuring. Mean loss change in nats, mean KL in nats.
MAX_NLL_INCREASE = .01
MAX_MEAN_KL = .01
TARGET_TPS = 15000


@contextmanager
def configured(model, mode, prepared, rows):
    """One benchmark setting, applied to `rows`-row forwards and then undone."""
    from benchmarks.run_linux_high_batch_w8a8 import override
    from isocline_infer.models.fp16_accumulation import scoped
    accumulation = {"reference": "off", "int8_gate": "off", "int8_gate_all": "all"}.get(mode, mode)
    with scoped(model, accumulation):
        if mode not in INT8_MODES:
            yield
            return
        counts = [[0, 0] for _ in prepared]
        with override(prepared, "gate", rows, counts):
            yield
        if any(gate == 0 for gate, _ in counts):
            raise RuntimeError("INT8 gate/up did not run in every layer")


def commit_id():
    # A downloaded ZIP has no Git history.
    r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, capture_output=True)
    return r.stdout.strip() if r.returncode == 0 else "unknown"


def quality_verdict(q):
    """Upper end of the 95% interval must stay inside the loss limit."""
    return (q["nonfinite_windows"] == 0
            and q["nll_increase"] + 1.96 * q["nll_increase_se"] <= MAX_NLL_INCREASE
            and q["mean_kl"] <= MAX_MEAN_KL)


def summarize_windows(rows):
    good = [r for r in rows if r["finite"]]
    out = dict(windows=len(rows), nonfinite_windows=len(rows) - len(good))
    if len(good) < 2:
        return dict(out, tokens=0, reference_nll=None, nll_increase=math.inf,
                    nll_increase_se=math.inf, mean_kl=math.inf, top1_agreement=0.)
    deltas = [r["nll_delta"] for r in good]
    mean = sum(deltas) / len(deltas)
    var = sum((d - mean) ** 2 for d in deltas) / (len(deltas) - 1)
    n = sum(r["tokens"] for r in good)
    return dict(out, tokens=n,
                reference_nll=sum(r["reference_nll"] for r in good) / len(good),
                nll_increase=mean, nll_increase_se=math.sqrt(var / len(deltas)),
                mean_kl=sum(r["kl"] for r in good) / len(good),
                top1_agreement=sum(r["top1"] for r in good) / n)


def compare_window(torch, reference, candidate, labels, chunk=64):
    F = torch.nn.functional
    finite = bool(torch.isfinite(candidate).all())
    row = dict(tokens=labels.numel(), finite=finite, reference_nll=0., nll_delta=0., kl=0., top1=0)
    for i in range(0, labels.numel(), chunk):
        a = F.log_softmax(reference[i:i + chunk].float(), dim=-1)
        b = F.log_softmax(candidate[i:i + chunk].float(), dim=-1)
        y = labels[i:i + chunk]
        ra, rb = F.nll_loss(a, y, reduction="sum").item(), F.nll_loss(b, y, reduction="sum").item()
        row["reference_nll"] += ra
        row["nll_delta"] += rb - ra
        row["kl"] += (a.exp() * (a - b)).sum().item()
        row["top1"] += int((a.argmax(-1) == b.argmax(-1)).sum())
    for k in ("reference_nll", "nll_delta", "kl"):
        row[k] /= labels.numel()
    return row


def load_windows(tokenizer, text_file, width, count):
    files = [text_file] if text_file else sorted(ROOT.glob("*.md")) + sorted((ROOT / "docs").rglob("*.md"))
    text = "\n\n".join(f.read_text(encoding="utf-8", errors="replace") for f in files)
    ids = tokenizer.encode(text, add_special_tokens=False)
    windows = [ids[i:i + width + 1] for i in range(0, len(ids) - width, width)]
    if len(windows) < 8:
        raise ValueError("Need at least 8 windows of text; pass a longer --text-file")
    step = max(1, len(windows) // count)
    return windows[::step][:count]


def measure_quality(torch, model, windows, modes, prepared=()):
    rows = {m: [] for m in modes}
    for w in windows:
        ids = torch.tensor([w[:-1]], device="cuda")
        labels = torch.tensor(w[1:], device="cuda")
        reference = model(ids)[0]
        if not bool(torch.isfinite(reference).all()):
            raise RuntimeError("Reference FP16 logits are not finite on this text")
        for m in modes:
            with configured(model, m, prepared, len(labels)):
                candidate = model(ids)[0]
            rows[m].append(compare_window(torch, reference, candidate, labels))
            del candidate
        del reference
    gc.collect(); torch.cuda.empty_cache()
    return {m: summarize_windows(r) for m, r in rows.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-path", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--cases", nargs="+", default=["256:256"])
    p.add_argument("--modes", nargs="+", choices=(*MODES, *INT8_MODES), default=list(MODES))
    p.add_argument("--text-file", type=Path, help="Held-out UTF-8 text; default is this repo's docs")
    p.add_argument("--windows", type=int, default=64)
    p.add_argument("--window-tokens", type=int, default=256)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--steps", type=int, default=12)
    a = p.parse_args()
    cases = parse_cases(a.cases)
    if (a.output_dir.exists() or not 8 <= a.windows <= 512 or not 32 <= a.window_tokens <= 1024
            or a.warmup < 2 or a.steps < 4 or a.warmup + a.steps + 1 > 16):
        p.error("Fresh output, 8..512 windows of 32..1024 tokens, warmup>=2, warmup+steps<=15 required")
    int8 = any(m in INT8_MODES for m in a.modes)
    if int8 and (a.window_tokens not in INT8_ROWS or any(b not in INT8_ROWS for b, _ in cases)):
        p.error("INT8 modes need 128 or 256 rows and window tokens")
    configure_linux_threading()
    from run_isocline_infer_v2 import plan, clean_environment
    from benchmarks.run_linux_tuned_w8a8 import overrides
    env = plan("small-fp16", model_path=a.model_path)["environment"]
    env.update(overrides("tuned"))
    env.update({"ISOCLINE_INFER_" + k: v for k, v in dict(
        BATCHED_GRAPH="0", PADDED_GRAPH="0", HIGH_CONCURRENCY_GRAPH="0", FUSED_GRAPH_METADATA="0",
        PACKED_BATCH_METADATA="1", COMPACT_DECODE_METADATA="1", VECTORIZED_DECODE="1",
        CHUNKED_DECODE="1", CHUNKED_DECODE_ALIGNMENT="1", COLD_PREFILL_GRAPH="0",
        W8A8_MODE="off", W8A8_GRAPH_PLAN="", EXPERIMENTAL_DECODE="off", ATTENTION_PRECISION="legacy",
        PACKED_QKV="0", PROFILE="0", BLOCK_TABLE_GQA="0", BLOCK_TABLE_GQA_GRAPH="0",
        REUSE_GRAPH_METADATA="1", MAX_DECODE_GRAPHS="4").items()})
    env = clean_environment(os.environ, env)
    os.environ.clear(); os.environ.update(env)

    import torch
    from transformers import AutoTokenizer
    from benchmarks.profile_linux_smooth_w8a8 import load_profile_model
    from benchmarks.run_linux_attention_quality import text_windows
    from benchmarks.run_linux_direct_block_ablation import run_arm
    from benchmarks.run_linux_fused_w8a8_ablation import runtime_probe
    from benchmarks.run_linux_high_batch_w8a8 import timing_gate
    from isocline_infer.kernels.preload import preload_cuda_extensions
    from isocline_infer.models import fp16_accumulation
    from isocline_infer.models.block_table_decode import eligible_model
    from isocline_infer.models.weight_loader import load_model
    torch.set_num_threads(1)
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) != (8, 6):
        raise RuntimeError("SM86 CUDA required")
    if not fp16_accumulation.available():
        raise RuntimeError("PyTorch 2.7 or newer required")
    torch.backends.cuda.matmul.allow_tf32 = False
    a.output_dir.mkdir(parents=True)
    profiles = ("reference", *a.modes)
    q = dict(complete=False, scope=__doc__, runtime=runtime_probe(), model=str(a.model_path),
             commit=commit_id(),
             limits=dict(nll_increase=MAX_NLL_INCREASE, mean_kl=MAX_MEAN_KL), quality={}, cases=[])
    persist = lambda: save(a.output_dir / "fp16_accumulation.json", q)
    persist()
    model = load_profile_model(torch, load_model, a.model_path)
    preload_cuda_extensions()
    if not eligible_model(model, torch):
        raise RuntimeError("Expected ordinary FP16 SM86 Qwen2.5-0.5B")
    tok = AutoTokenizer.from_pretrained(str(a.model_path), local_files_only=True)
    prepared = ()
    if int8:
        from benchmarks.run_linux_high_batch_w8a8 import prepare_caches
        from isocline_infer.models.w8a8_smoothing import calibrate
        scales, q["calibration"] = calibrate(model, a.model_path, "smooth_mlp")
        prepared = prepare_caches(torch, model, scales)
        del scales
        persist()
    try:
        with torch.inference_mode():
            q["quality"] = measure_quality(
                torch, model, load_windows(tok, a.text_file, a.window_tokens, a.windows), a.modes, prepared)
            for r in q["quality"].values():
                r["passed"] = quality_verdict(r)
            persist()
            for b, c in cases:
                rows = text_windows(tok, c + 1, 12)
                case = dict(batch=b, context=c, sweeps=[], result={})
                q["cases"].append(case)
                for order in (profiles, tuple(reversed(profiles))):
                    sweep = {}
                    case["sweeps"].append(sweep)
                    for m in order:
                        # Installed after FP16 prefill, before graph capture.
                        sweep[m], _ = run_arm(
                            torch, model, rows, b, c, a.warmup, a.steps, True, graph=True,
                            mlp_override=configured(model, m, prepared, b))
                        persist()
                        print("TIMING", b, c, m, sweep[m].get("executor_output_tps", sweep[m]["status"]), flush=True)
                for m in a.modes:
                    case["result"][m] = timing_gate(case["sweeps"], m, profiles=profiles)
                persist()
            q["complete"] = True
    finally:
        persist()
    print(f"\n{'rows/ctx':>9} {'mode':>14} {'tok/s':>8} {'speedup':>8} {'loss +':>8} {'KL':>8} {'top-1':>7}  verdict")
    for case in q["cases"]:
        for m in profiles:
            tps = [s[m].get("executor_output_tps") for s in case["sweeps"]]
            if None in tps:
                print(f"{case['batch']}/{case['context']} {m}: skipped (not enough GPU memory)")
                continue
            mean = sum(tps) / len(tps)
            head = f"{case['batch']:>4}/{case['context']:<4} {m:>14} {mean:>8.0f}"
            if m == "reference":
                print(head)
                continue
            r, t = q["quality"][m], case["result"][m]
            verdict = ("quality ok" if r["passed"] else "QUALITY FAIL") + (
                "" if t.get("stable") else ", timing unstable") + (", 15K reached" if mean >= TARGET_TPS else "")
            print(f"{head} {t.get('min_speedup', 0):>7.2f}x {r['nll_increase']:>8.4f} {r['mean_kl']:>8.4f} "
                  f"{r['top1_agreement']:>7.2%}  {verdict}")
    print(json.dumps(dict(complete=q["complete"], report=str(a.output_dir / "fp16_accumulation.json"))))


if __name__ == "__main__":
    main()
