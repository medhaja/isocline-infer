"""Check the bundled V1 evidence. This does not rerun GPU workloads."""
import argparse
import hashlib
import json
import math
from pathlib import Path

ROOT=Path(__file__).resolve().parent/"evidence"
MODES=("fp16","int8","int4","activation_weighted","gptq_block","quality550")
PACKED=("activation_weighted","gptq_block","quality550")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(name):
    return json.loads((ROOT/name).read_text(encoding="utf-8"))


def require(condition, message):
    if not condition:
        raise SystemExit("INVALID RELEASE EVIDENCE: "+message)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-dir",type=Path,default=None,
                   help="Optionally verify original uploaded logs/archive SHA-256")
    a=p.parse_args()
    meta=read("release_evidence.json")
    for name,expected in meta["evidence_sha256"].items():
        require(Path(name).name==name and sha(ROOT/name)==expected,"checksum mismatch: "+name)
    r=read("serving_results.json")
    q=read("quality_results.json")
    c=read("checkpoint_roundtrips.json")
    fixed=read("fixed32_requests.json")
    require(meta["regression"]["passed"]==1775 and meta["regression"]["subtests_passed"]==24
            and meta["regression"]["failed"]==0,"unexpected regression results")
    require(len(r)==12 and {(v["workload"],v["mode"],v["trial"]) for v in r}==
            {(w,m,1) for w in ("historical","fixed32") for m in MODES},"serving run set")
    for row in r:
        is_fixed=row["workload"]=="fixed32"
        n,budget=(128,4096) if is_fixed else (64,6400)
        require(row["successful"]==n and row["expected_token_budget"]==budget
                and 0<row["generated_tokens"]<=budget and row["idle_invariants"] is True,
                "server request accounting")
        require(row["full_token_budget"]==(row["generated_tokens"]==budget),
                "full token budget status")
        require(row["elapsed_s"]>0 and math.isclose(row["aggregate_tps"],
                row["generated_tokens"]/row["elapsed_s"],abs_tol=.2),"TPS accounting")
        require(row["replays"]>0 and math.isclose(row["graph_coverage_pct"],
                100*row["replays"]/(row["replays"]+row["fallbacks"]),abs_tol=.02),
                "graph accounting")
        if is_fixed:
            f=fixed[row["mode"]]
            require(f["cap"]==32 and f["requested"]==128 and not f["failures"],
                    "fixed workload settings")
            ids=[x["index"] for x in f["requests"]]
            require(sorted(ids)==list(range(128)) and all(x["tokens"]==32 and
                    x["finish_reason"]=="length" for x in f["requests"]),"fixed request budgets")
            a0=f["server_final"]
            require(a0["generated_tokens"]==4096==row["generated_tokens"]
                    and a0["accepted"]==128==a0["completed"] and a0["ready"]
                    and all(a0[k]==0 for k in ("failed","cancelled","rejected","outstanding_requests"))
                    and not a0["fatal_error"],"fixed server final counts")
            i=f["idle"]
            require(i["active_requests"]==0==i["request_block_references"]
                    and i["free_blocks"]+i["used_physical_blocks"]==1024
                    and i["used_physical_blocks"]==i["cached_blocks"]==i["evictable_blocks"],
                    "fixed idle page/cache ownership")
    require(sum(x["successful"] for x in r)==1152,"total requests")
    require(sum(x["generated_tokens"] for x in r)==meta["serving_totals"]["generated_tokens"],
            "total generated tokens")
    require({v["mode"] for v in c}==set(PACKED),"checkpoint modes")
    for x in c:
        require(x["exact_reference_tensors"]==459==x["exact_native_tensors"]
                and x["exact_reference_logits"] and x["standalone_tokenizer"],
                "checkpoint reference roundtrip")
        require(x["native_parity"]["max_relative_rmse"]<=.02 and
                x["native_parity"]["min_logit_cosine"]>=.999,"checkpoint native parity")
    require(q["settings"]["calibration_prompts"]==32 and
            q["settings"]["holdout_prompts"]==20 and
            q["settings"]["teacher_forced_holdout_tokens"]==243 and
            len(q["results"])==6,"quality evaluation metadata")
    require(q["native_parity"]["comparison"]["top1_matches"]==263
            and q["native_parity"]["comparison"]["positions"]==263,"GPTQ parity")
    if a.source_dir is not None:
        for name,expected in meta["original_source_sha256"].items():
            require(sha(a.source_dir/name)==expected,"original source mismatch: "+name)
        print("Original source SHA-256 checks passed.")
    print("V1 evidence checks passed: 1775 tests + 24 subtests; 12 serving runs;")
    print("1152 successful requests; 768 fixed-cap requests; 3 packed checkpoint roundtrips.")
    print("This verifies saved evidence, not a fresh GPU execution.")


if __name__=="__main__":
    main()
