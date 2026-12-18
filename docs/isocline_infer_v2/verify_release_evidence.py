"""Verify V2 M9 evidence integrity and independently recompute release gates (CPU only)."""
import hashlib
import json
import math
from pathlib import Path
import statistics

ROOT=Path(__file__).resolve().parent/"evidence"
EXPECTED={
 "fp16_weights_fp16_kv":("fp16",192.0),
 "int8_weights_fp16_kv":("fp16",192.0),
 "int4_weights_fp16_kv":("fp16",192.0),
 "int4_weights_int8_g32_kv":("int8_g32",108.0),
 "int4_weights_mixed_kv":("k8g8_v4a16",96.0),
 "gptq_style_int4_fp16_kv":("fp16",192.0),
}
CASES={"1.5b":("original_short_c1","holdout_short_c4","original_long_c1",
               "original_long_c4","holdout_mixed_c4"),
       "3b":("short_c1","long_c1","long_c4")}

def require(condition,message):
    if not condition:raise ValueError(message)

def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def close(a,b):
    return math.isclose(a,b,rel_tol=1e-9,abs_tol=1e-9)

def signature(rows,ids):
    return [(r["index"],r["prompt_tokens"],r["tokens"],r["finish_reason"],r["text"],
             tuple(r["token_ids"]) if ids else None) for r in rows]

def verify(root=ROOT):
    root=Path(root)
    manifest=load(root/"manifest.json")
    require(set(manifest["files"])=={"m9_summary.json","m9_regression_summary.json","m4c_quality_summary.json"},
            "Unexpected evidence manifest")
    for f,expected in manifest["files"].items():
        require(hashlib.sha256((root/f).read_bytes()).hexdigest()==expected,"Evidence hash mismatch: "+f)
    s=load(root/"m9_summary.json");reg=load(root/"m9_regression_summary.json")
    require(s["regression"]==reg and reg["all_tests_passed"] is True and reg["returncode"]==0,"Regression failed")
    require(reg["junit"]["tests"]==reg["junit"]["passed_junit"]==2575 and
            all(reg["junit"][k]==0 for k in ("errors","failures","skipped")),"JUnit counters mismatch")
    require(s["complete"] and s["small_complete"] and s["small_equal_budget"] and s["large_complete"]
            and not s["production_defaults_changed"] and s["repeats"]==2,"Unexpected matrix status")
    q=s["combined_cache_quality"]
    require(q["complete"] and q["weights"]=="int4_adaptive_g64" and q["steps"]==8
            and q["max_raw_rmse_gate"]==.12 and q["top1_gate"]==.90 and q["top5_gate"]==.95,
            "Quality configuration mismatch")
    qualified={}
    for mode in ("int8_g32","k8g8_v4a16"):
        outcomes=[]
        for suite in ("original","holdout"):
            records=[r for r in q[suite] if r["arm"]==mode]
            require(len(records)==1,"Missing quality record")
            r=records[0]
            passed=(r["samples"]==27 and r["graph_replays"]>0 and
                    0<=r["max_relative_logit_rmse"]<=.12 and
                    .90<=r["top1_agreement"]<=1 and .95<=r["top5_inclusion"]<=1)
            require(passed==r["passes"],"Quality pass flag mismatch")
            outcomes.append(passed)
        qualified[mode]=all(outcomes)
    require(qualified==q["qualified"]=={"int8_g32":False,"k8g8_v4a16":True},
            "Unexpected combined KV quality disposition")
    require(hashlib.sha256((root/"m4c_quality_summary.json").read_bytes()).hexdigest()==
            s["prior_cache_evidence"]["sha256"],"Prior cache evidence mismatch")
    trials=s["small_trials"]
    require(len(trials)==12 and set(s["small_summary"])==set(EXPECTED),"Missing small-model trials")
    for profile,(kv,pool) in EXPECTED.items():
        rows=[r for r in trials if r["profile"]==profile]
        require(sorted(r["trial"] for r in rows)==[1,2],"Wrong trial count: "+profile)
        for r in rows:
            require(r["kv"]==kv and close(r["kv_pool_mib"],pool)
                    and r["successful"]==128 and r["generated_tokens"]==r["expected_token_budget"]==4096
                    and r["full_token_budget"] and r["idle_invariants"] and r["short_requests"]==0
                    and r["elapsed_s"]>0 and close(r["aggregate_tps"],4096/r["elapsed_s"]),"Trial failed: "+profile)
        x=s["small_summary"][profile]
        require(x["combined_cache_quality_pass"]==qualified.get(kv),"Summary quality mismatch")
        for metric in ("aggregate_tps","initial_allocated_mib","peak_allocated_mib","peak_reserved_mib","kv_pool_mib"):
            require(close(x[metric],statistics.median(r[metric] for r in rows)),"Median mismatch: "+profile)
        if qualified.get(kv) is False:
            require(x["speedup_vs_fp16_weights_fp16_kv"] is None
                    and x["speedup_vs_int4_weights_fp16_kv"] is None,"Failed quality credited")
    require(set(s["large_models"])==set(CASES),"Large models missing")
    bad=[]
    for size,names in CASES.items():
        m=s["large_models"][size]
        require(m["preflight_pass"] and set(m["summary"])==set(names),"Large preflight/cases mismatch")
        for name in names:
            case=m["arm"]["cases"][name];r=m["summary"][name];rows=case["trials"];ids=size=="1.5b"
            require(len(rows)==2 and case["complete"] and r["complete"],"Incomplete large trial")
            sig=signature(case["warmup"]["requests"],ids)
            parity=all(signature(t["requests"],ids)==sig for t in
                       [case["warmup"],*rows,*case["capture_excluded"]])
            full=all(t["full_token_budget"] and t["graph"]["captures"]==0 and
                     sum(x["tokens"] for x in t["requests"])==16*len(t["requests"]) and close(t["aggregate_tps"],sum(x["tokens"] for x in t["requests"])/t["elapsed_s"])
                     for t in rows)
            require(full and parity==r["repeat_parity"] and r["timing_comparable"]==parity
                    and r["exact_token_ids"]==ids,"Large gate mismatch: "+name)
            require(close(r["aggregate_tps"],statistics.median(t["aggregate_tps"] for t in rows)),"Large median mismatch")
            if not parity:bad.append((size,name))
    require(bad==[("1.5b","original_long_c4")] and s["large_repeat_parity"] is False,
            "Unexpected large parity disposition")
    print("V2 evidence verified: 2539 tests + 36 subtests; 12/12 full-budget small trials; 7/8 large cases repeat-qualified.")
    print("INT4+INT8 KV excluded by quality; 1.5B original long C4 excluded by exact token drift.")
    return s

if __name__=="__main__":
    verify()
