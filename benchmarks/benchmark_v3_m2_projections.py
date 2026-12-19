"""V3-M2: isolated Qwen2.5-0.5B projection timings and NVTX capture target.

Synthetic inputs, exact model geometries, serving's base adaptive dispatcher.
No checkpoint load, HTTP serving, scheduling, or runtime change.
"""
import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess

RANGE = "isocline_m2_projection"
GROUP = 64


@dataclass(frozen=True)
class Shape:
    k: int
    n: int
    bias: bool


SHAPES = {
    "q": Shape(896, 896, True),
    "kv": Shape(896, 128, True),
    "o": Shape(896, 896, False),
    "gate_up": Shape(896, 4864, False),
    "down": Shape(4864, 896, False),
    "lm_head": Shape(896, 151936, False),
}


def cases():
    return [(name, m, backend)
            for name in SHAPES
            for m in ((1, 4) if name == "lm_head" else (1, 4, 64))
            for backend in (("fp16",) if name == "lm_head" else ("fp16", "adaptive"))]


# Selected counter captures, not a claim about which backend is fastest.
CAPTURES = (
    ("lm_head", 1, "fp16"), ("lm_head", 4, "fp16"),
    ("q", 1, "adaptive"), ("kv", 1, "adaptive"), ("o", 1, "adaptive"),
    ("gate_up", 1, "adaptive"), ("gate_up", 4, "adaptive"),
    ("gate_up", 64, "adaptive"), ("down", 1, "adaptive"),
    ("down", 64, "adaptive"), ("gate_up", 1, "fp16"),
    ("gate_up", 64, "fp16"),
)


def validate_geometry(config):
    expected = dict(model_type="qwen2", hidden_size=896, num_attention_heads=14,
                    num_key_value_heads=2, num_hidden_layers=24,
                    intermediate_size=4864, vocab_size=151936)
    if any(config.get(key) != value for key, value in expected.items()):
        raise ValueError("Expected the Qwen2.5-0.5B geometry used by V2/M1")


def case_id(case):
    name, m, backend = case
    if case not in cases():
        raise ValueError(f"Unsupported projection case: {case}")
    return f"{name}_m{m}_{backend}"


def seed_for(name, m):
    # Same deterministic data for the FP16 / W4A16 comparison, independent
    # of process, invocation order and Python's randomized hash seed.
    return int.from_bytes(hashlib.sha256(f"313:{name}:{m}".encode()).digest()[:4], "little")


def timing_summary(samples):
    if not samples or any(not math.isfinite(x) or x <= 0 for x in samples):
        raise ValueError("Nonpositive or non-finite timing")
    return dict(samples_us=samples, median_us=statistics.median(samples),
                min_us=min(samples), max_us=max(samples))


def write(path, obj):
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")


def commit_id():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"],
                                       text=True, timeout=5).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def make_op(torch, case, dispatch):
    from torch.nn import functional as F
    name, m, backend = case
    shape = SHAPES[name]
    torch.manual_seed(seed_for(name, m))
    w = (torch.randn(shape.n, shape.k, device="cuda") / math.sqrt(shape.k)).half()
    x = torch.randn(m, shape.k, device="cuda", dtype=torch.float16)
    bias = (torch.randn(shape.n, device="cuda") * .1).half() if shape.bias else None
    dense = F.linear(x, w, bias)
    if backend == "fp16":
        expected = F.linear(x.float(), w.float(), None if bias is None else bias.float())
        fn = lambda: F.linear(x, w, bias)
        selected = "fp16"
        weight_bytes = w.numel() * w.element_size()
    else:
        from isocline_infer.models.int4_quantization import Int4Linear, quantize_groupwise_int4
        from isocline_infer.models.int4_native_model import NativeInt4Linear
        q, s = quantize_groupwise_int4(w, GROUP)
        ref = Int4Linear(q, s, shape.k, GROUP, bias)
        native = NativeInt4Linear(ref, dispatch)
        expected = ref(x)
        selected = dispatch.backend(x, q, GROUP, bias)
        fn = lambda: native(x)
        weight_bytes = q.numel() * q.element_size() + s.numel() * s.element_size()
    actual = fn()
    if actual.shape != (m, shape.n) or not torch.isfinite(actual).all().item():
        raise RuntimeError("Invalid projection output")
    torch.testing.assert_close(actual.float(), expected.float(), atol=.006, rtol=.005)
    err = actual.float() - dense.float()
    stats = dict(case=case_id(case), projection=name, m=m, n=shape.n, k=shape.k,
                 bias=shape.bias, backend=backend, selected_backend=selected,
                 seed=seed_for(name, m), group_size=GROUP if backend == "adaptive" else None,
                 weight_bytes=weight_bytes, parity_passed=True,
                 max_abs_vs_reference=(actual.float()-expected.float()).abs().max().item(),
                 relative_rmse_vs_fp16=(err.square().mean().sqrt() /
                     dense.float().square().mean().sqrt().clamp_min(1e-12)).item())
    # fn retains exactly the data it needs; expected remains for graph parity.
    return fn, expected, stats


def measure(torch, fn, expected, loops, graph_ops, repeats):
    def span(call, count, denominator):
        samples = []
        for _ in range(repeats):
            torch.cuda.synchronize()
            a = torch.cuda.Event(enable_timing=True)
            b = torch.cuda.Event(enable_timing=True)
            a.record()
            for _ in range(count):
                call()
            b.record()
            b.synchronize()
            samples.append(a.elapsed_time(b)*1000/denominator)
        return timing_summary(samples)

    for _ in range(5):
        fn()
    eager = span(fn, loops, loops)

    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(5):
            fn()
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(graph_ops):
            output = fn()
    for _ in range(5):
        graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(output.float(), expected.float(), atol=.006, rtol=.005)
    captured = span(graph.replay, loops, loops*graph_ops)
    return dict(eager=eager, graph=captured, graph_parity_passed=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("timing", "capture", "list-captures"), required=True)
    p.add_argument("--model-config", type=Path, default=Path("models/qwen-0.5b/config.json"))
    p.add_argument("--profile", type=Path, default=Path("int4_dispatch_sm86_g64.json"))
    p.add_argument("--shape", choices=tuple(SHAPES))
    p.add_argument("--rows", type=int)
    p.add_argument("--backend", choices=("fp16", "adaptive"))
    p.add_argument("--loops", type=int, default=20)
    p.add_argument("--graph-ops", type=int, default=8)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--output", type=Path)
    a = p.parse_args(argv)
    if a.mode == "list-captures":
        print(json.dumps([dict(shape=s, rows=m, backend=b, id=case_id((s,m,b)))
                          for s,m,b in CAPTURES]))
        return
    if a.output is None or a.output.exists():
        p.error("A new --output path is required")
    if min(a.loops, a.graph_ops, a.repeats) <= 0:
        p.error("Positive timing arguments required")
    if a.mode == "capture":
        case = (a.shape, a.rows, a.backend)
        if case not in cases():
            p.error("Specify a valid --shape, --rows and --backend")
        workload = [case]
    else:
        if any(x is not None for x in (a.shape, a.rows, a.backend)):
            p.error("Case selection is only supported with --mode capture")
        workload = cases()
    config_bytes = a.model_config.read_bytes()
    validate_geometry(json.loads(config_bytes.decode("utf-8-sig")))
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    torch.backends.cuda.matmul.allow_tf32 = False
    props = torch.cuda.get_device_properties(0)
    dispatch = None
    profile_hash = None
    if any(b == "adaptive" for _,_,b in workload):
        from isocline_infer.kernels.int4_dispatch_profile import DispatchProfile
        from isocline_infer.models.int4_native_model import ModelInt4Dispatch
        profile_hash = hashlib.sha256(a.profile.read_bytes()).hexdigest()
        profile = DispatchProfile.load(a.profile)
        if profile.group_size != GROUP:
            raise ValueError("Expected G64 dispatch")
        dispatch = ModelInt4Dispatch(profile, "cuda:0")
    result = dict(schema=1, mode=a.mode, commit=commit_id(), gpu=props.name,
                  capability=list(torch.cuda.get_device_capability(0)),
                  sm_count=props.multi_processor_count, torch=str(torch.__version__),
                  cuda=torch.version.cuda, model_config_sha256=hashlib.sha256(config_bytes).hexdigest(),
                  dispatch_profile_sha256=profile_hash, synthetic=True, rows=[])
    if a.mode == "timing":
        result["timing"] = dict(loops=a.loops, graph_ops=a.graph_ops, repeats=a.repeats)
    with torch.inference_mode():
        for case in workload:
            fn, expected, row = make_op(torch, case, dispatch)
            if a.mode == "timing":
                row.update(measure(torch, fn, expected, a.loops, a.graph_ops, a.repeats))
            else:
                for _ in range(5):
                    fn()
                torch.cuda.synchronize()
                # Exactly one *logical* operation; retain all kernels (including
                # Split-K reduction and bias). No timing in the replay profiler.
                torch.cuda.nvtx.range_push(RANGE)
                try:
                    output = fn()
                    torch.cuda.synchronize()
                finally:
                    torch.cuda.nvtx.range_pop()
                torch.testing.assert_close(output.float(), expected.float(), atol=.006, rtol=.005)
                del output
            result["rows"].append(row)
            print(json.dumps(row, allow_nan=False), flush=True)
            del fn, expected
    result["complete"] = True
    write(a.output, result)
    print(f"V3-M2 {a.mode} PASS: {len(workload)} projection cases", flush=True)


if __name__ == "__main__":
    main()
