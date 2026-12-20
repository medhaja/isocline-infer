import unittest

from benchmarks.run_linux_idle_coalesce import (
    PROFILES, overrides, measure_coalescing, validate_stats, qualified_proof,
)
from benchmarks.benchmark_cross_engine import digest
from isocline_infer.server.idle_coalesce import FLAG, new_stats


class BenchmarkTests(unittest.TestCase):
    def test_single_factor(self):
        ref=overrides("reference_before")
        self.assertEqual(ref,overrides("reference_after"))
        for k,ms in PROFILES.items():
            v=overrides(k)
            self.assertEqual(v.pop(FLAG),str(ms))
            self.assertEqual(v,{k:x for k,x in ref.items() if k!=FLAG})

    def test_disabled_wait_rejected(self):
        s=new_stats(0)
        s["waited_ms"]=1
        with self.assertRaises(ValueError):
            validate_stats(s,0)

    def test_invalid_counts(self):
        s=new_stats(5)
        s["additional_requests"]=1
        with self.assertRaises(ValueError):
            validate_stats(s,5)

    def test_measured_deltas(self):
        before=dict(new_stats(5),windows=1,initial_requests=1,
                    additional_requests=3,first_batch_requests=4,waited_ms=4.)
        after=dict(before,windows=2,initial_requests=3,additional_requests=5,
                   first_batch_requests=8,waited_ms=7.)
        snaps=[dict(case="x",phase=phase,metrics={"idle_coalesce":state})
               for phase,state in (("after_warmup",before),("after_measured",after))]
        report={"runs":[dict(id="x",concurrency=4,rows=[{}]*4)]}
        r=measure_coalescing(snaps,report,5)[0]
        self.assertEqual(r["mean_first_batch_requests"],4.)
        self.assertEqual(r["mean_wait_ms"],3.)
        self.assertEqual(r["additional_requests"],2)
        with self.assertRaises(ValueError):
            measure_coalescing(snaps+snaps[:1],report,5)
        with self.assertRaises(ValueError):
            measure_coalescing(snaps,report,2)

    def test_historical_quality_gate(self):
        manifest={"cases":[]}
        row=dict(checkpoints=1024,exact_logit_rows=1024,max_abs_error=0,top1_mismatches=0)
        nll=dict(tokens=992,nll=2.0)
        proof=dict(complete=True,qualified=["paired"],model="/model",
                   workload_sha256=digest(manifest),
                   results={"paired":{str(k):row.copy() for k in (1,4,16,32)}},
                   nll={"off":nll,"paired":nll.copy()})
        self.assertTrue(qualified_proof(proof,manifest,"/model"))
        proof["results"]["paired"]["32"]["top1_mismatches"]=1
        self.assertFalse(qualified_proof(proof,manifest,"/model"))


if __name__=="__main__":
    unittest.main()
