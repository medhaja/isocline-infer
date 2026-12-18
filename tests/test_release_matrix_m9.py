"""Host-only verification of release matrix, quality and regression gates."""
import copy
from pathlib import Path
import tempfile
import unittest

from benchmarks.benchmark_release_matrix_m9 import (
    SMALL_METRICS,qualify_cache,summarize_small,summarize_large,
)
from benchmarks.run_v2_m9_regression import parse_junit


def evidence():
    row=dict(max_relative_logit_rmse=.1,top1_agreement=.95,top5_inclusion=1.,
             samples=27,graph_replays=8,passes=True)
    rows=[dict(arm=arm,**row) for arm in ("int8_g32","mixed_native")]
    return dict(schema=1,mode="k8g8_v4a16",steps=8,max_raw_rmse_gate=.12,
                top1_gate=.9,top5_gate=.95,original=copy.deepcopy(rows),holdout=copy.deepcopy(rows),
                selected=["mixed_native"])


def small(profile,kv,tps,budget=True):
    r={k:1.0 for k in SMALL_METRICS}
    r.update(profile=profile,kv=kv,aggregate_tps=tps,full_token_budget=budget,
             successful=128,generated_tokens=4096 if budget else 4095)
    return r


def large_wave(text="same",captures=0):
    return dict(requests=[dict(index=0,tokens=16,prompt_tokens=55,finish_reason="length",text=text)],
                full_token_budget=True,aggregate_tps=12.,ttft_p50_s=.2,completion_p50_s=1.2,
                graph=dict(captures=captures,replays=15,memory=dict(peak_allocated_mib=1.,peak_reserved_mib=2.)))


class TestRelease(unittest.TestCase):
    def test_previous_smoke_gate(self):
        e=evidence()
        self.assertEqual(qualify_cache(e),{"int8_g32":True,"k8g8_v4a16":True})
        e["holdout"][1]["top1_agreement"]=.85
        self.assertFalse(qualify_cache(e)["k8g8_v4a16"])

    def test_smoke_reject_bad_schema(self):
        e=evidence();e["mode"]="another"
        with self.assertRaises(ValueError):qualify_cache(e)

    def test_speedup_gates(self):
        ref="fp16_weights_fp16_kv";cand="int4_weights_mixed_kv"
        rows=[small(ref,"fp16",100.),small(cand,"k8g8_v4a16",120.)]
        expected={ref:1,cand:1}
        q={"k8g8_v4a16":True}
        self.assertAlmostEqual(summarize_small(rows,expected,q)[cand]["speedup_vs_"+ref],1.2)
        q["k8g8_v4a16"]=False
        self.assertIsNone(summarize_small(rows,expected,q)[cand]["speedup_vs_"+ref])
        q["k8g8_v4a16"]=True
        rows[1]["full_token_budget"]=False
        self.assertIsNone(summarize_small(rows,expected,q)[cand]["speedup_vs_"+ref])
        rows[1]["full_token_budget"]=True
        self.assertIsNone(summarize_small(rows,{ref:2,cand:2},q)[cand]["speedup_vs_"+ref])

    def test_large_repeat_parity(self):
        case=dict(warmup=large_wave(),trials=[large_wave(),large_wave()],
                  capture_excluded=[],complete=True)
        signature=lambda rows:[r["text"] for r in rows]
        out=summarize_large({"test":case},signature,False)["test"]
        self.assertTrue(out["repeat_parity"] and out["timing_comparable"])
        self.assertFalse(out["exact_token_ids"])
        case["capture_excluded"].append(large_wave("drift",1))
        self.assertFalse(summarize_large({"test":case},signature,False)["test"]["timing_comparable"])

    def test_junit_pass_skip_and_failure_totals(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"junit.xml"
            p.write_text('<testsuites><testsuite tests="5" failures="1" errors="0" skipped="1">'
                         '<testcase classname="a" name="b"><skipped message="GPU missing"/></testcase>'
                         '</testsuite></testsuites>',encoding="utf-8")
            r=parse_junit(p)
            self.assertEqual(r["passed_junit"],3)
            self.assertEqual(r["skip_details"][0]["reason"],"GPU missing")


if __name__=="__main__":unittest.main()
