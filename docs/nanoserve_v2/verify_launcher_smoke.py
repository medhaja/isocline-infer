"""CPU-only verification of final V2 launcher evidence, including first failure."""
from pathlib import Path
import hashlib
import json
import math

def verify(evidence=None):
    base=Path(evidence) if evidence else Path(__file__).resolve().parent/"evidence"
    data=base/"m10_launcher_smoke.json"
    expected=(base/"m10_launcher_smoke.sha256").read_text().split()[0]
    if hashlib.sha256(data.read_bytes()).hexdigest()!=expected:
        raise ValueError("M10 smoke evidence checksum mismatch")
    report=json.loads(data.read_text(encoding="utf-8"))
    initial=report["initial_run"];retry=report["isolated_retry"]
    profiles=("small-fp16","small-int8","small-int4","small-mixed-kv",
              "small-gptq","medium-int4","large-int4")
    if tuple(x["profile"] for x in initial)!=profiles or len(retry)!=1 or retry[0]["profile"]!="large-int4":
        raise ValueError("Unexpected profile coverage")
    if any(x["passed"] is not True for x in initial[:-1]) or initial[-1]["passed"] is not False or not initial[-1]["error"]:
        raise ValueError("Initial attempt disposition differs from source")
    for row in initial[:-1]+retry:
        if (row["passed"] is not True or row["generated_tokens"]!=16 or
            row["finish_reason"]!="length" or not row["completion"].strip() or
            not math.isfinite(row["startup_seconds"]) or row["startup_seconds"]<=0):
            raise ValueError("Invalid successful smoke record: "+row["profile"])
    if report["all_profiles_passed_at_least_once"] is not True or report["initial_failure_root_cause"]!="unknown":
        raise ValueError("Release qualification mismatch")
    print("PASS: 7/7 distinct profiles validated across initial run + isolated retry.")
    print("NOTE: 3B first startup failed; retry passed; root cause unknown.")
    return report

if __name__=="__main__":
    verify()
