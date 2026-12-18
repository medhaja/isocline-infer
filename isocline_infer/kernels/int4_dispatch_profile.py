"""Offline selection from the full, successful V3 benchmark (stdlib only)."""
from dataclasses import dataclass
import csv
import io
import json
import math
from pathlib import Path
import re
from types import MappingProxyType

SHAPES = {(896,896): True, (896,128): True, (896,4864): False, (4864,896): False}
ROWS = (1,2,4,8,16,32,64)
SPLITS = (1,2,4,8,16,32)
CANDIDATES = ("v1", "v2", *(f"v3_s{s}" for s in SPLITS))
FOOTER = "ALL NATIVE INT4 SPLIT-K BENCHMARK PARITY CHECKS PASSED"


def read_log(path):
    data = Path(path).read_bytes()
    return data.decode("utf-16" if data.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig")


def verify_tests(text):
    # Use the last pytest summary, not a substring in a test name.
    lines = [line for line in text.splitlines() if re.match(r"^=+ .* in [\d.]+s.* =+$", line.strip())]
    if not lines or not re.search(r"\b329 passed\b", lines[-1]):
        raise ValueError("Expected successful standalone V3 run: 329 passed")
    if re.search(r"\b(failed|error|errors|skipped|xfailed|xpassed|deselected)\b", lines[-1], re.I):
        raise ValueError("V3 test summary contains non-passing cases")


def choose(times, margin=.05):
    """Prefer lower scratch use if within margin of fastest native candidate."""
    if not 0 <= margin <= .2:
        raise ValueError("margin must be between 0 and .2")
    best = min(times.values())
    # Candidate order favors no-workspace kernels, then ascending split.
    return next(c for c in CANDIDATES if c in times and times[c] <= best*(1+margin))


def build_profile(benchmark, tests, margin=.05):
    verify_tests(tests)
    lines = benchmark.strip().splitlines()
    if not lines or lines[-1].strip() != FOOTER:
        raise ValueError("Missing final benchmark parity success marker")
    meta = next((json.loads(line) for line in lines if line.startswith('{"gpu":')), None)
    if not meta or meta.get("group_size") not in (32,64,128):
        raise ValueError("Missing/invalid benchmark metadata")
    if sorted(meta.get("requested_splits", [])) != list(SPLITS):
        raise ValueError("Run default full split sweep")
    if any(type(meta.get(k)) is not int or meta[k] <= 0 for k in ("ops","replays","repeats","sm_count")):
        raise ValueError("Invalid benchmark timing metadata")
    if meta["repeats"] < 3:
        raise ValueError("At least three benchmark repeats required")
    start = next((i for i,line in enumerate(lines) if line.startswith("K,N,M,")), None)
    if start is None:
        raise ValueError("Missing CSV header")
    reader = csv.DictReader(io.StringIO("\n".join(lines[start:-1])))
    records = []
    seen = set()
    for row in reader:
        k,n,m = (int(row[c]) for c in ("K","N","M"))
        key = (k,n,m)
        if key in seen or (k,n) not in SHAPES or m not in ROWS:
            raise ValueError(f"Unexpected/duplicate shape {key}")
        seen.add(key)
        timings = {c:float(row[c+"_us"]) for c in (*CANDIDATES,"fp16","v3_auto","int4_reference")}
        if not all(math.isfinite(t) and t > 0 for t in timings.values()):
            raise ValueError(f"Invalid timing {key}")
        native = {c:timings[c] for c in CANDIDATES if not c.startswith("v3_s") or
                  min(int(c[4:]), (k+63)//64) == 1 or
                  4*m*n*min(int(c[4:]), (k+63)//64) <= 64*1024*1024}
        selected = choose(native,margin)
        records.append(dict(k=k,n=n,m=m,bias=SHAPES[k,n],backend=selected,
                            selected_us=timings[selected],fp16_us=timings["fp16"],
                            best_native_us=min(native.values())))
    if seen != {(k,n,m) for k,n in SHAPES for m in ROWS}:
        raise ValueError("Incomplete default benchmark shape sweep")
    return dict(schema=1, gpu=meta["gpu"], torch=meta["torch"], sm_count=meta["sm_count"],
                group_size=meta["group_size"], margin=margin, entries=records)


@dataclass(frozen=True)
class DispatchProfile:
    gpu: str
    torch_version: str
    sm_count: int
    group_size: int
    entries: object

    @classmethod
    def from_dict(cls, data):
        if data.get("schema") != 1 or data.get("group_size") not in (32,64,128):
            raise ValueError("Unsupported profile")
        entries = {}
        for r in data["entries"]:
            k,n,m = (r[x] for x in ("k","n","m"))
            b = r["bias"]
            choice = r["backend"]
            key = (k,n,m,b)
            if (k,n) not in SHAPES or m not in ROWS or type(b) is not bool or b != SHAPES[k,n] or key in entries:
                raise ValueError(f"Invalid shape entry {key}")
            if choice not in CANDIDATES:
                raise ValueError("Invalid backend")
            entries[key] = choice
        if len(entries) != len(SHAPES)*len(ROWS):
            raise ValueError("Incomplete profile")
        return cls(data["gpu"],data["torch"],data["sm_count"],data["group_size"],MappingProxyType(entries))

    @classmethod
    def load(cls, path):
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8-sig")))

    def validate_device(self, gpu, torch_version, sm_count):
        if (gpu,torch_version,sm_count) != (self.gpu,self.torch_version,self.sm_count):
            raise ValueError("Profile GPU/PyTorch/SM count mismatch; regenerate on target")

    def select(self,k,n,m,group_size,bias):
        if group_size != self.group_size:
            return "v1"
        return self.entries.get((k,n,m,bias),"v1")
