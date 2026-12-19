import json
from pathlib import Path
import tempfile
import unittest

from benchmarks.benchmark_cross_engine import MODEL, digest
from benchmarks.run_sglang_comparison import (
    baseline, command, comparison, sglang_capacity, validate_report,
)


def fixtures():
    prompt = {"prompt_tokens":128, "messages":[{"role":"user","content":"test"}]}
    c = dict(id="p128_c1_r1", prompt_tokens=128, concurrency=1, repeat=1, cap=32,
             warmup=[prompt], requests=[prompt])
    manifest = dict(schema=1, model=MODEL, model_snapshot="snapshot", cases=[c])
    report = dict(complete=True, workload_sha256=digest(manifest), runs=[
        dict(**{k:v for k,v in c.items() if k not in ("warmup","requests")},
             summary=dict(requested=1, successful=1, failed=0, prompt_mismatches=0,
                          input_tokens=128, output_tokens=32, early_or_nonlength=0,
                          fixed_budget_qualified=True, actual_output_tps=32,
                          ttft={"p50_ms":20}))])
    return manifest, report


class SGLangComparisonTests(unittest.TestCase):
    def test_command(self):
        cmd = command("/sgl/bin/python", "/model", 8011)
        self.assertEqual(cmd[:4], ["/sgl/bin/python", "-u", "-m", "sglang.launch_server"])
        for flag, value in (("--dtype","half"), ("--kv-cache-dtype","auto"),
                            ("--context-length","2048"), ("--max-running-requests","32"),
                            ("--chunked-prefill-size","256"), ("--max-total-tokens","16384"),
                            ("--page-size","16"), ("--cuda-graph-max-bs","32"),
                            ("--attention-backend","flashinfer"), ("--host","127.0.0.1")):
            self.assertEqual(cmd[cmd.index(flag)+1], value)
        self.assertIn("--disable-radix-cache", cmd)

    def test_fallback(self):
        cmd = command("/sgl/bin/python", "/model", 8011, "triton")
        self.assertEqual(cmd[cmd.index("--attention-backend")+1], "triton")
        self.assertEqual(cmd[cmd.index("--sampling-backend")+1], "pytorch")

    def test_capacity(self):
        self.assertEqual(sglang_capacity("max_total_num_tokens=16384, chunked_prefill_size=256")["observed_slots"],16384)
        self.assertTrue(sglang_capacity("max_total_num_tokens=16384, chunked_prefill_size=256")["verified"])
        self.assertFalse(sglang_capacity("max_total_tokens=16384")["verified"])
        self.assertFalse(sglang_capacity("max_total_num_tokens=16384, chunked_prefill_size=256\n"
                                        "max_total_num_tokens=4096, chunked_prefill_size=256")["verified"])

    def test_baseline_and_snapshot_guard(self):
        m, r = fixtures()
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for name, value in (("workload.json",m),
                    ("summary.json",dict(model="/model/snapshot",complete=True,workload_sha256=digest(m))),
                    ("vllm/report.json",r), ("isocline/report.json",r)):
                path = folder/name
                path.parent.mkdir(exist_ok=True)
                path.write_text(json.dumps(value))
            self.assertEqual(baseline(folder, Path("/model/snapshot"))[0],m)
            with self.assertRaises(ValueError):
                baseline(folder, Path("/model/different"))
            m["cases"][0]["cap"] = 16
            (folder/"workload.json").write_text(json.dumps(m))
            with self.assertRaises(ValueError):
                baseline(folder, Path("/model/snapshot"))

    def test_report_guard(self):
        m, r = fixtures()
        validate_report(r,m)
        r["runs"][0]["summary"]["output_tokens"] = 31
        with self.assertRaises(ValueError):
            validate_report(r,m)
        r["runs"][0]["summary"]["output_tokens"] = 32
        r["runs"][0]["repeat"] = 2
        with self.assertRaises(ValueError):
            validate_report(r,m)

    def test_three_way_gate(self):
        m, r = fixtures()
        row = comparison({n:r for n in ("vllm","isocline","sglang")})[0]
        self.assertEqual(row["isocline_over_sglang"],1)
        self.assertFalse(row["matched_capacity_qualified"])
        _, early = fixtures()
        early["runs"][0]["summary"].update(fixed_budget_qualified=False, output_tokens=20,
                                             early_or_nonlength=1)
        row = comparison(dict(vllm=r,isocline=r,sglang=early))[0]
        self.assertFalse(row["fixed_budget_qualified"])
        self.assertNotIn("isocline_over_sglang", row)


if __name__ == "__main__":
    unittest.main()
