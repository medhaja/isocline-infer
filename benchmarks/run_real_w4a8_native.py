"""Native INT4 MMA W4A8 decode-only preflight; not serving or quality evidence."""
import gc

from benchmarks.run_real_w4a8 import main as run, baseline_tile, tiles, packed_reference, projection_error
from benchmarks.run_gpu_roofline import event_timings, gpu_snapshot
from benchmarks.run_paired_kv_gather import paired_summary
from benchmarks.run_real_w8a8_gemm import bitwise
from isocline_infer.kernels.w4a8_native import VARIANTS, REUSE_VARIANTS

DEFAULT_CASES = ("head:1", "head:16", "head:32", "gate_up:32")


def rank(sweeps, *, require_v2=False):
    if len(sweeps) != 2 or set(sweeps[0]["candidates"]) != set(sweeps[1]["candidates"]):
        raise ValueError("Require two matching sweeps")
    out = []
    for name in sweeps[0]["candidates"]:
        rows = [s["candidates"][name] for s in sweeps]
        if any(r.get("status") != "ok" or r.get("kernel_exact") is not True
               or not r.get("vs_w8", {}).get("stable") or not r.get("vs_v1", {}).get("stable")
               for r in rows):
            continue
        gains = [r["vs_w8"]["speedup"] for r in rows]
        v1 = [r["vs_v1"]["speedup"] for r in rows]
        if require_v2:
            if any(not r.get("vs_v2", {}).get("stable") for r in rows):
                continue
            v2 = [r["vs_v2"]["speedup"] for r in rows]
            if min(v2) <= 1.05:
                continue
        if min(gains) > 1.05 and min(v1) > 1.05:
            entry = dict(candidate=name, variant=rows[0]["variant"],
                         min_speedup=min(gains), speedups=gains,
                         min_v1_speedup=min(v1), v1_speedups=v1)
            if require_v2:
                entry.update(min_v2_speedup=min(v2),v2_speedups=v2)
            out.append(entry)
    return sorted(out, key=lambda r: r["min_speedup"], reverse=True)


def benchmark_case(torch, kind, m, mod, packed, scales, g, panels, repeats, update, *, reuse=False):
    from isocline_infer.kernels.w8a8_triton import linear as w8linear
    from isocline_infer.kernels.w4a8_triton import linear as v1linear
    from isocline_infer.kernels.w4a8_native import pack_weights, linear, load_extension
    if not 1 <= m <= 32:
        raise ValueError("Native INT4 preflight only supports decode M<=32")
    if reuse and m < 17:
        raise ValueError("Reuse experiment requires 17<=M<=32")
    ext = load_extension()
    qw, sw, inv = mod.w8a8_weight, mod.w8a8_scales, mod.w8a8_inverse
    n, k = qw.shape
    bt = baseline_tile(kind, m, k, n)
    if bt is None:
        raise ValueError("Reference W8A8 shape unavailable")
    native = pack_weights(packed)
    # Choose the fastest V1 configuration on the current machine, rather
    # than comparing against an artificially slow unpacked reference.
    variants = ({"w%d_n%d_m%d" % v: v for v in REUSE_VARIANTS} if reuse else
                {"w%d_n%d" % v: v for v in VARIANTS})
    idx = torch.arange(min(n, 512), device=qw.device)*n//min(n, 512)
    sm = min(m, 8)
    def w8(x):
        return w8linear(x, qw, sw, tile=bt, inverse_scale=inv)
    refs = [w8(x) for x in panels]
    oracles = [packed_reference(torch, x[:sm].contiguous(), packed, scales, g, inv, idx) for x in panels]
    def v1(x, tile):
        return v1linear(x, packed, scales, group_size=g, tile=tile, inverse_scale=inv)
    w8bytes = qw.numel()*qw.element_size()+sw.numel()*sw.element_size()
    w4bytes = native.numel()*native.element_size()+scales.numel()*scales.element_size()
    result = dict(kind=kind, M=m, K=k, N=n, group_size=g, reference_tile=bt,
                  native_extension=ext.__file__, weight_bytes_w8=w8bytes, weight_bytes_w4=w4bytes,
                  weight_compression=w8bytes/w4bytes, sweeps=[], gpu_before=gpu_snapshot())
    # Validate full matrices against V1 on both panels and sampled independent oracle.
    v1tiles = tiles(m, g)
    v1refs = [v1(x, v1tiles[0]) for x in panels]
    if not all(bitwise(torch, y[:sm].index_select(1, idx), o) for y, o in zip(v1refs, oracles)):
        raise RuntimeError("V1 independent oracle mismatch")
    for si, order in enumerate((list(variants), list(reversed(variants)))):
        x = panels[si]
        # Exact V1 tiles only; time selection on this panel.
        v1t = {}
        for t in v1tiles:
            if not bitwise(torch, v1(x, t), v1refs[si]):
                raise RuntimeError("V1 tile drift")
            v1t[t] = event_timings(torch, lambda: v1(x, t), repeats, graph=True)
        best = min(v1t, key=lambda t: v1t[t]["median_ms"])
        if reuse:
            def v2(p, variant):
                return linear(p,native,scales,group_size=g,variant=variant,inverse_scale=inv)
            v2t = {}
            for variant in VARIANTS:
                if not bitwise(torch,v2(x,variant),v1refs[si]):
                    raise RuntimeError("V2 baseline drift")
                v2t[variant] = event_timings(torch,lambda: v2(x,variant),repeats,graph=True)
            best_v2 = min(v2t,key=lambda v:v2t[v]["median_ms"])
        sweep = dict(v1_tiles=[dict(tile=t,timing=v1t[t]) for t in v1tiles], v1_tile=best,
                     w8_before=event_timings(torch, lambda: w8(x), repeats, graph=True),
                     v1_before=event_timings(torch, lambda: v1(x,best), repeats, graph=True),
                     candidates={})
        if reuse:
            sweep.update(v2_variants=[dict(variant=v,timing=v2t[v]) for v in VARIANTS],
                         v2_variant=best_v2,
                         v2_before=event_timings(torch,lambda: v2(x,best_v2),repeats,graph=True))
        for name in order:
            variant = variants[name]
            row = dict(variant=variant, status="pending")
            def fn(p):
                return linear(p, native, scales, group_size=g, variant=variant, inverse_scale=inv)
            try:
                exact, independent, errors = [], [], []
                for p, v, ref, oracle in zip(panels, v1refs, refs, oracles):
                    y = fn(p)
                    exact.append(bitwise(torch, y, v))
                    independent.append(bitwise(torch, y[:sm].index_select(1, idx), oracle))
                    errors.append(projection_error(torch, ref, y, kind))
                    del y
                row.update(kernel_exact=all(exact) and all(independent),
                           exact_full_panels=exact, exact_oracle_panels=independent,
                           oracle_rows=sm, oracle_columns=len(idx), projection_error=errors)
                if row["kernel_exact"]:
                    row["timing"] = event_timings(torch, lambda: fn(x), repeats, graph=True,label=name)
                    row["status"] = "ok"
                else:
                    row["status"] = "math_failed"
            except Exception as exc:
                torch.cuda.synchronize()
                row.update(status="unavailable", error=repr(exc))
            sweep["candidates"][name] = row
            print(kind,m,"group",g,name,row["status"],row.get("timing",{}).get("median_ms"),flush=True)
            gc.collect()
        if reuse:
            sweep["v2_after"] = event_timings(torch,lambda: v2(x,best_v2),repeats,graph=True)
        sweep["v1_after"] = event_timings(torch, lambda: v1(x,best), repeats, graph=True)
        sweep["w8_after"] = event_timings(torch, lambda: w8(x), repeats, graph=True)
        for row in sweep["candidates"].values():
            if row["status"] == "ok":
                row["vs_w8"] = paired_summary(sweep["w8_before"],sweep["w8_after"],row["timing"])
                row["vs_v1"] = paired_summary(sweep["v1_before"],sweep["v1_after"],row["timing"])
                if reuse:
                    row["vs_v2"] = paired_summary(sweep["v2_before"],sweep["v2_after"],row["timing"])
        result["sweeps"].append(sweep)
        update(result)
    result["ranked"] = rank(result["sweeps"],require_v2=reuse)
    result["gpu_after"] = gpu_snapshot()
    return result


if __name__ == "__main__":
    run(benchmark=benchmark_case, default_cases=DEFAULT_CASES,
        scope="Experimental native INT4 MMA W4A8 decode GEMMs; no model quality or serving TPS")
