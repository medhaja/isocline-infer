import asyncio
from pathlib import Path
import tempfile
import unittest
from unittest.mock import AsyncMock, patch

from benchmarks.benchmark_cross_engine import benchmark
from benchmarks.run_linux_scheduler_budget import PROFILES, command, settled, measure_deltas


def snap(completed, iterations, generated, replays, graph_rows, fallbacks, mean):
    return dict(ready=True, fatal_error=None, completed=completed, accepted=completed,
                failed=0, outstanding_requests=0, generated_tokens=generated,
                scheduler=dict(running=0, waiting=0, iterations=iterations,
                generated_tokens=generated, preemptions=0, mean_batch_tokens=mean,
                kv={"decode_graphs":dict(replays=replays, real_rows=graph_rows,
                    fallbacks=fallbacks, fallback_reasons={"prefill_or_mixed":fallbacks},
                    captures=1,padding_rows=0)}))


class SchedulerBudgetTests(unittest.TestCase):
    def test_profile_parameters(self):
        self.assertEqual(list(PROFILES.values()),[256,512,1024,2048,4096,256])
        cmd = command("budget_1024","/model",8011)
        self.assertIn("budget_1024",cmd)
        self.assertNotIn("--profile-host",cmd)
        self.assertIn("--profile-host",command("reference_before","/model",8011,True))
        with self.assertRaises(ValueError):
            command("bad","/model",8011)

    def test_settled_snapshot(self):
        a = snap(16,10,32,8,28,2,2)
        self.assertTrue(settled(a,16))
        self.assertFalse(settled(a,15))
        a["scheduler"]["generated_tokens"] = 31
        self.assertFalse(settled(a,16))
        a["scheduler"]["generated_tokens"] = 32
        a["outstanding_requests"]=1
        self.assertFalse(settled(a,16))

    def test_measured_deltas(self):
        a=snap(1,4,4,3,3,1,4)
        b=snap(3,10,12,8,10,2,5)
        shots=[dict(case="one",phase="after_warmup",metrics=a),
               dict(case="one",phase="after_measured",metrics=b)]
        rep=dict(runs=[dict(id="one",concurrency=2,summary=dict(output_tokens=8))])
        row=measure_deltas(shots,rep)[0]
        self.assertEqual(row["iterations"],6)
        self.assertEqual(row["graph_replays"],5)
        self.assertEqual(row["graph_rows"],7)
        self.assertEqual(row["fallbacks"],1)
        self.assertEqual(row["mean_scheduled_tokens"],34/6)
        b["scheduler"]["generated_tokens"]=11
        with self.assertRaises(ValueError):
            measure_deltas(shots,rep)

    def test_checkpoints_outside_waves(self):
        events=[]
        async def fake_wave(*args):
            events.append("wave")
            return {"failed":0,"prompt_mismatches":0,"fixed_budget_qualified":True},[]
        def checkpoint(case,phase):
            events.append(phase)
        manifest=dict(cases=[dict(id="case",cap=1,concurrency=1,warmup=[{}],requests=[{}])])
        with tempfile.TemporaryDirectory() as d, patch("benchmarks.benchmark_cross_engine.wave",new=fake_wave):
            report=asyncio.run(benchmark("http://localhost","model",manifest,
                                Path(d)/"report.json",checkpoint=checkpoint))
        self.assertTrue(report["complete"])
        self.assertEqual(events,["wave","after_warmup","wave","after_measured"])


if __name__ == "__main__":
    unittest.main()
