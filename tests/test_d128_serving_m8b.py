"""Host-only tests for M8B capture audit and exact-token timing gates."""
import copy
import unittest

from benchmarks.benchmark_native_d128_serving_m8b import (
    audited_replays,build_prompt,check_capture_delta,compare_case,
    first_difference,preflight_parity,resolve_prompt,signature,
)


def wave(native=False,score=10.,tokens=None,width=2048):
    if tokens is None:tokens=list(range(16))
    return dict(requests=[dict(index=0,prompt_tokens=1155,tokens=len(tokens),
                    finish_reason="length",token_ids=tokens,text="same decoded text")],
        full_token_budget=len(tokens)==16,aggregate_tps=score,ttft_p50_s=1.,
        completion_p50_s=2.,graph=dict(captures=0,native_replays=15 if native else 0,
            replays=15,greedy_rows=15,keys={f"1x{width}:greedy":15},
            memory=dict(peak_allocated_mib=1400.,peak_reserved_mib=1700.)))


def arm(native=False,score=10.):
    return dict(warmup=wave(native,score),trials=[wave(native,score),wave(native,score)],
                capture_excluded=[],complete=True)


class TestAudit(unittest.TestCase):
    def test_capture_proof(self):
        self.assertEqual(check_capture_delta(True,28,84),84)
        self.assertEqual(check_capture_delta(False,28,0),0)
        for native,delta in ((True,0),(True,56),(True,85),(False,84)):
            with self.assertRaises(RuntimeError):
                check_capture_delta(native,28,delta)

    def test_audit_per_key(self):
        records={"1x2048:greedy":{"backend":"d128","dispatch_delta":84},
                 "4x2048:greedy":{"backend":"d128","dispatch_delta":84}}
        self.assertEqual(audited_replays({"1x2048:greedy":3,"4x2048:greedy":7},records,True,28),10)
        with self.assertRaises(RuntimeError):
            audited_replays({"2x2048:greedy":1},records,True,28)
        with self.assertRaises(RuntimeError):
            audited_replays({"1x2048:greedy":1},records,False,28)


class TestGate(unittest.TestCase):
    def test_exact_token_gate(self):
        a,b=arm(),arm(True,12.)
        r=compare_case(a,b,True,required_width=2048)
        self.assertTrue(r["quality_pass"])
        self.assertTrue(r["comparable"])
        self.assertAlmostEqual(r["speedup"],1.2)

    def test_identical_text_different_tokens(self):
        a,b=arm(),arm(True)
        b["trials"][0]["requests"][0]["token_ids"][7]=100
        r=compare_case(a,b,True)
        self.assertFalse(r["quality_pass"])
        self.assertIsNone(r["speedup"])
        self.assertEqual(r["first_differences"][0]["first_token_difference"],7)

    def test_reference_repeat_drift(self):
        a,b=arm(),arm(True)
        a["trials"][1]["requests"][0]["token_ids"][0]=123
        self.assertFalse(compare_case(a,b,True)["exact_output_parity"])

    def test_capture_excluded_quality_still_counts(self):
        a,b=arm(),arm(True)
        row=wave(True,tokens=[9]*16)
        row["graph"]["captures"]=1
        b["capture_excluded"].append(row)
        self.assertFalse(compare_case(a,b,True)["quality_pass"])

    def test_missing_coverage_and_capture(self):
        a,b=arm(),arm(True)
        for row in b["trials"]:row["graph"]["native_replays"]=0
        self.assertIsNone(compare_case(a,b,True)["speedup"])
        b=arm(True)
        b["trials"][0]["graph"]["captures"]=1
        self.assertFalse(compare_case(a,b,True)["capture_free"])
        self.assertIsNone(compare_case(a,b,True)["speedup"])

    def test_wrong_width_and_no_preflight(self):
        a,b=arm(),arm(True)
        self.assertFalse(compare_case(a,b,True,required_width=1024)["comparable"])
        self.assertFalse(compare_case(a,b,False)["quality_pass"])

    def test_control_diagnostic_without_native_replays(self):
        a,b=arm(),arm(score=12)
        r=compare_case(a,b,True,need_native=False,required_width=2048)
        self.assertTrue(r["comparable"])

    def test_early_stop_equal_quality_not_same_budget(self):
        a,b=arm(),arm(True)
        for d,native in ((a,False),(b,True)):
            d["warmup"]=wave(native,tokens=[1,2])
            d["trials"]=[wave(native,tokens=[1,2])]
        r=compare_case(a,b,True)
        self.assertTrue(r["quality_pass"])
        self.assertFalse(r["comparable"])

    def test_request_order_not_identity(self):
        a=wave()["requests"]
        b=copy.deepcopy(a)
        r=copy.deepcopy(a[0]);r["index"]=1;r["token_ids"]=[15]*16
        a.append(r)
        b.insert(0,copy.deepcopy(r))
        b[0]["request_id"]="random-id"
        self.assertEqual(signature(a),signature(b))
        self.assertIsNone(first_difference(signature(a),signature(b)))

    def test_preflight_all_prompt_metadata(self):
        p=dict(preflight=dict(preflight=dict(passed=True,tokens=[[1,2]]),
                prompt_lengths={"x":[100]},repetitions={"x":[0]}))
        q=copy.deepcopy(p)
        self.assertTrue(preflight_parity(p,q))
        q["preflight"]["repetitions"]["x"]=[1]
        self.assertFalse(preflight_parity(p,q))


class TestHoldout(unittest.TestCase):
    def test_tokenizer_sizing(self):
        class Tokenizer:
            def encode_chat(self,messages):
                return messages[0]["content"].split()
        for kind,target,high in (("holdout_mid",800,1020),("holdout_long",1180,1400)):
            n,ids=resolve_prompt(Tokenizer(),kind,2)
            self.assertGreaterEqual(len(ids),target)
            self.assertLessEqual(len(ids),high)
            self.assertEqual(ids,build_prompt(kind,2,n).split())


if __name__=="__main__":
    unittest.main()
