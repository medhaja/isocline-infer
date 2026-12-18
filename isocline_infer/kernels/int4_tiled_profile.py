"""Validated exact-shape overlay for the measured V2-M1 tiled kernels."""
import hashlib
import json
import math
from pathlib import Path
from types import MappingProxyType

from isocline_infer.kernels.int4_dispatch_profile import DispatchProfile, SHAPES

ROWS = (1, 4, 8, 16, 32, 64, 128, 256)
TILES = ("16x64", "32x32", "32x64", "16x128")
MIN_SPEEDUP = 1.10
KIND = "isocline-infer-int4-tiled-m2"
KEYS = {(k,n,m,b) for (k,n),b in SHAPES.items() for m in ROWS}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def digest(data):
    return hashlib.sha256(json.dumps(data,sort_keys=True,separators=(",",":"),
                                     allow_nan=False).encode("utf-8")).hexdigest()


def _number(value):
    return type(value) in (int,float) and math.isfinite(value) and value > 0


def shape_key(r):
    key = (r["k"],r["n"],r["m"],r["bias"])
    if any(type(v) is not int for v in key[:3]) or type(key[3]) is not bool or key not in KEYS:
        raise ValueError(f"Unmeasured shape {key}")
    return key


def legacy_backend(base,key):
    k,n,m,b=key
    return base.entries.get(key,"v1" if m<=2 else "v3_auto" if m<=64 else "v2")


def validate_overlay(data, base_data):
    base = DispatchProfile.from_dict(base_data)
    if (data.get("schema") != 1 or data.get("kind") != KIND or
        data.get("group_size") != 64 or base.group_size != 64 or
        data.get("capability") != [8,6] or data.get("minimum_speedup") != MIN_SPEEDUP):
        raise ValueError("Unsupported tiled overlay")
    if data.get("base_profile_sha256") != digest(base_data):
        raise ValueError("Tiled overlay base profile mismatch")
    if (data.get("gpu"),data.get("torch"),data.get("sm_count")) != (base.gpu,base.torch_version,base.sm_count):
        raise ValueError("Tiled overlay GPU/PyTorch/SM mismatch")
    routes={}
    for r in data["routes"]:
        key=shape_key(r)
        if key in routes or r["tile"] not in TILES or r["legacy_backend"]!=legacy_backend(base,key):
            raise ValueError(f"Invalid or duplicate tiled route {key}")
        old,tiled,adaptive=(r[x] for x in ("best_previous_us","tiled_us","adaptive_us"))
        if not all(_number(t) for t in (old,tiled,adaptive)) or old > adaptive or old/tiled < MIN_SPEEDUP:
            raise ValueError(f"Invalid timing margin {key}")
        routes[key]=(r["tile"],r["legacy_backend"])
    return MappingProxyType(routes)


def load_overlay(path,base_path):
    return validate_overlay(read_json(path),read_json(base_path))


def build_overlay(log,tests,base_data):
    import re
    summaries=[l.strip() for l in tests.splitlines() if re.match(r"^=+ .* in [\d.]+s.* =+$",l.strip())]
    if not summaries or not re.search(r"\b310 passed\b",summaries[-1]) or re.search(
            r"\b(failed|error|errors|skipped|xfailed|xpassed|deselected)\b",summaries[-1]):
        raise ValueError("Require complete 310-pass M1 test log")
    if not log.strip().endswith("ALL INT4 TENSOR TILED BENCHMARK PARITY CHECKS PASSED"):
        raise ValueError("Require successful full M1 benchmark")
    records=[json.loads(l) for l in log.splitlines() if l.startswith("{")]
    settings=[r for r in records if r.get("stage")=="settings"]
    summaries=[r for r in records if r.get("stage")=="summary"]
    if len(settings)!=1 or len(summaries)!=1 or summaries[0].get("parity_shapes")!=len(KEYS):
        raise ValueError("Incomplete M1 metadata")
    meta=settings[0]
    base=DispatchProfile.from_dict(base_data)
    if (meta.get("group_size")!=64 or meta.get("capability")!=[8,6] or
            set(meta.get("rows",[]))!=set(ROWS) or tuple(meta.get("tiles",[]))!=TILES or
            any(type(meta.get(k)) is not int or meta[k]<=0 for k in ("ops","replays","repeats")) or
            meta["repeats"]<5 or
            (meta["gpu"],meta["torch"],meta["sm_count"])!=(base.gpu,base.torch_version,base.sm_count)):
        raise ValueError("Unexpected M1 benchmark target/settings")
    routes=[]; seen=set(); wins=0
    for r in records:
        if r.get("stage")!="shape":continue
        key=shape_key(r)
        if key in seen or r["adaptive_backend"]!=legacy_backend(base,key):
            raise ValueError(f"Duplicate or incompatible base route {key}")
        seen.add(key)
        times=r["timings_us"]
        old_names=("gemm","splitk_auto","adaptive")+(("gemv",) if key[2]<=64 else ())
        new_names=tuple("tiled_"+t for t in TILES)
        if not all(_number(times.get(n)) for n in old_names+new_names):
            raise ValueError(f"Bad M1 timings {key}")
        for name in old_names+new_names:
            errors=r["errors"][name]
            if any(type(errors[k]) not in (int,float) or not math.isfinite(errors[k]) or errors[k]<0
                   for k in ("max_abs","relative_rmse")) or errors["relative_rmse"]>.005:
                raise ValueError(f"Invalid M1 parity record {key}")
        old=min(old_names,key=times.__getitem__)
        tiled=min(new_names,key=times.__getitem__)
        if r["best_previous"]!=old or r["best_tiled"]!=tiled:
            raise ValueError(f"Inconsistent M1 winner {key}")
        ratio=times[old]/times[tiled]
        wins+=int(ratio>=1.05)
        if ratio>=MIN_SPEEDUP:
            routes.append(dict(k=key[0],n=key[1],m=key[2],bias=key[3],tile=tiled[6:],
                               legacy_backend=r["adaptive_backend"],best_previous_us=times[old],
                               tiled_us=times[tiled],adaptive_us=times["adaptive"]))
    if seen!=KEYS or wins!=summaries[0].get("tiled_wins_at_least_5pct"):
        raise ValueError("Incomplete or inconsistent M1 shape sweep")
    result=dict(schema=1,kind=KIND,group_size=64,capability=[8,6],minimum_speedup=MIN_SPEEDUP,
                gpu=meta["gpu"],torch=meta["torch"],sm_count=meta["sm_count"],
                base_profile_sha256=digest(base_data),routes=routes)
    validate_overlay(result,base_data)
    return result
