import copy
import unittest

from benchmarks.run_linux_attention_ablation import (
    PROFILES, command, overrides, summarize,
)


def fixtures():
    report = dict(complete=True, workload_sha256="same", runs=[dict(
        id="p128_c1_r1", prompt_tokens=128, concurrency=1, cap=32, repeat=1,
        summary=dict(fixed_budget_qualified=True, actual_output_tps=100,
                     ttft={"p50_ms":20}, output_tokens=32, early_or_nonlength=0),
        rows=[dict(index=0,text_sha256="exact")])])
    rs = {name:copy.deepcopy(report) for name in PROFILES}
    rs["native_decode"]["runs"][0]["summary"]["actual_output_tps"] = 125
    records = [dict(engine=name,capacity=dict(verified=True, observed_slots=16384,
                                              observed_blocks=1024)) for name in PROFILES]
    return rs, records


class AttentionAblationTests(unittest.TestCase):
    def test_single_factor_profiles(self):
        ref = overrides("reference_before")
        self.assertEqual(overrides("reference_after"),ref)
        self.assertEqual(overrides("native_decode"),{**ref,"ISOCLINE_INFER_NATIVE_PAGED_ATTENTION":"1"})
        self.assertEqual(overrides("guarded_prefill"),{**ref,"ISOCLINE_INFER_PREFILL_ATTENTION":"guarded"})
        self.assertEqual(overrides("native_and_guarded"),
                         dict(ISOCLINE_INFER_NATIVE_PAGED_ATTENTION="1",
                              ISOCLINE_INFER_PREFILL_ATTENTION="guarded"))
        self.assertEqual(command("native_decode","/model",8011)[4:],
                         ["--serve-profile","native_decode","--model-path","/model","--port","8011"])

    def test_qualified_speedup(self):
        reports, records = fixtures()
        row = summarize(reports,records)[0]
        self.assertEqual(row["reference_tps"],100)
        self.assertTrue(row["reference_stable"])
        self.assertTrue(row["capacity_matched"])
        self.assertEqual(row["engines"]["native_decode"]["speedup_vs_reference"],1.25)
        self.assertTrue(row["engines"]["native_decode"]["conservative_candidate"])
        self.assertFalse(row["engines"]["guarded_prefill"]["conservative_candidate"])

    def test_mismatched_text(self):
        reports,records = fixtures()
        reports["native_decode"]["runs"][0]["rows"][0]["text_sha256"]="different"
        result = summarize(reports,records)[0]["engines"]["native_decode"]
        self.assertEqual(result["text_mismatches_vs_first_reference"],1)
        self.assertFalse(result["conservative_candidate"])

    def test_reference_drift(self):
        reports,records = fixtures()
        reports["reference_after"]["runs"][0]["summary"]["actual_output_tps"]=130
        row = summarize(reports,records)[0]
        self.assertFalse(row["reference_stable"])
        self.assertFalse(row["engines"]["native_decode"]["conservative_candidate"])
        reports["reference_after"]["runs"][0]["summary"]["actual_output_tps"]=100
        reports["reference_after"]["runs"][0]["rows"][0]["text_sha256"]="different"
        row = summarize(reports,records)[0]
        self.assertEqual(row["reference_text_mismatches"],1)
        self.assertFalse(row["engines"]["native_decode"]["conservative_candidate"])

    def test_capacity_and_budget_gates(self):
        reports,records = fixtures()
        records[0]["capacity"]["observed_slots"]=32768
        row = summarize(reports,records)[0]
        self.assertFalse(row["capacity_matched"])
        self.assertFalse(row["engines"]["native_decode"]["conservative_candidate"])
        reports["native_decode"]["runs"][0]["summary"]["fixed_budget_qualified"]=False
        row = summarize(reports,records)[0]
        self.assertNotIn("speedup_vs_reference",row["engines"]["native_decode"])

    def test_duplicate_hash_index(self):
        reports,records = fixtures()
        reports["native_decode"]["runs"][0]["rows"].append({"index":0,"text_sha256":"exact"})
        with self.assertRaises(ValueError):
            summarize(reports,records)


if __name__ == "__main__":
    unittest.main()
