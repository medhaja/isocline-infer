"""Offline gates for V10 benchmark environment, accounting and summaries."""
import copy
import unittest
from pathlib import Path

from benchmarks.benchmark_release_serving import (
    MODES,release_env,verify_startup,parse_fixed_record,summarize,
)


def sample():
    def metrics(n,tokens):
        return dict(accepted=n,completed=n,generated_tokens=tokens,outstanding_requests=0,
                    rejected=0,cancelled=0,failed=0,ready=True,fatal_error=None,
                    scheduler=dict(prefix=dict(cached_blocks=5,evictable_blocks=5,request_hit_rate=.98),
                      kv=dict(active_requests=0,request_block_references=0,free_blocks=1019,used_physical_blocks=5,
                        decode_graphs=dict(registry_capacity=12,max_context_padding_ratio=3,
                            metadata_reuse_enabled=True,padded_enabled=True,profile_enabled=False,
                            captures=2 if n else 0,replays=8 if n else 0,fallbacks=2 if n else 0,
                            padded_replays=5 if n else 0,real_rows=16 if n else 0,
                            padding_rows=4 if n else 0,greedy_replays=8 if n else 0,
                            memory_at_init=dict(allocated_mib=640),
                            memory_current=dict(allocated_mib=650,peak_allocated_mib=800,
                                                peak_reserved_mib=1000)))))
    return dict(requested=2,cap=32,elapsed_s=1.,before=metrics(0,0),after=metrics(2,64),
                requests=[dict(index=i,limit=32,tokens=32,prompt_tokens=43,finish_reason="length",
                               ttft_s=.1,completion_s=.8,queue_s=.01) for i in range(2)],failures=[])


class TestReleaseServing(unittest.TestCase):
    def test_env(self):
        base={"ISOCLINE_INFER_QUANTIZED_CHECKPOINT":"stale","ISOCLINE_INFER_MIXED_POLICY":"stale",
              "CUDA_LAUNCH_BLOCKING":"1"}
        for mode in MODES:
            e=release_env(base,mode,"profile.json","checkpoints")
            self.assertNotIn("CUDA_LAUNCH_BLOCKING",e)
            self.assertNotIn("ISOCLINE_INFER_MIXED_POLICY",e)
            self.assertEqual(e["ISOCLINE_INFER_INT4_GROUP_SIZE"],"64")
            if mode in ("fp16","int8","int4"):
                self.assertNotIn("ISOCLINE_INFER_QUANTIZED_CHECKPOINT",e)
                self.assertEqual(e["ISOCLINE_INFER_WEIGHT_QUANTIZATION"],mode)
            else:
                self.assertEqual(e["ISOCLINE_INFER_WEIGHT_QUANTIZATION"],"checkpoint")
                self.assertEqual(Path(e["ISOCLINE_INFER_QUANTIZED_CHECKPOINT"]).name,mode)
                self.assertEqual(e["ISOCLINE_INFER_INT4_BACKEND"],"adaptive")
                self.assertEqual(e["ISOCLINE_INFER_INT8_BACKEND"],"adaptive")

    def test_startup(self):
        verify_startup("Packed checkpoint: gptq_block; INT4=168, INT8=0, FP16=0\n"
                       "Checkpoint native modules: INT4=168/168; INT8=0/0","gptq_block")
        verify_startup("Packed checkpoint: quality550; INT4=96, INT8=72, FP16=0\n"
                       "Checkpoint native modules: INT4=96/96; INT8=72/72","quality550")
        verify_startup("INT4 backend: adaptive; native modules: 168/168","int4")
        with self.assertRaises(ValueError):verify_startup("Loading model.safetensors","gptq_block")

    def test_no_fp_load_checkpoint(self):
        with self.assertRaises(ValueError):
            verify_startup("Packed checkpoint: gptq_block; INT4=168, INT8=0, FP16=0\n"
                           "Checkpoint native modules: INT4=168/168; INT8=0/0\n"
                           "Loading model-00001-of-00002.safetensors","gptq_block")

    def validate(self,r):
        return parse_fixed_record(r,"int4",1,requests=2,cap=32)

    def test_fixed_full_budget(self):
        r=self.validate(sample())
        self.assertEqual(r["aggregate_tps"],64)
        self.assertTrue(r["full_token_budget"])
        self.assertEqual(r["graph_coverage_pct"],80)
        self.assertEqual(r["short_requests"],0)

    def test_fixed_short_not_comparable(self):
        s=sample();s["after"]["generated_tokens"]=63
        s["requests"][0]["tokens"]=31;s["requests"][0]["finish_reason"]="stop"
        r=self.validate(s)
        self.assertFalse(r["full_token_budget"])
        self.assertEqual(r["short_requests"],1)

    def test_client_server_token_disagreement(self):
        s=sample();s["after"]["generated_tokens"]=62
        with self.assertRaises(ValueError):self.validate(s)

    def test_duplicate_request(self):
        s=sample();s["requests"][1]["index"]=0
        with self.assertRaises(ValueError):self.validate(s)

    def test_over_budget(self):
        s=sample();s["requests"][0]["tokens"]=33
        with self.assertRaises(ValueError):self.validate(s)

    def test_idle_ownership(self):
        s=sample();s["after"]["scheduler"]["kv"]["free_blocks"]=1018
        with self.assertRaises(ValueError):self.validate(s)

    def test_graph_not_exercised(self):
        s=sample();s["after"]["scheduler"]["kv"]["decode_graphs"]["greedy_replays"]=0
        with self.assertRaises(ValueError):self.validate(s)

    def test_invalid_time(self):
        s=sample();s["requests"][0]["ttft_s"]=2.0
        with self.assertRaises(ValueError):self.validate(s)

    def test_missing_requests(self):
        s=sample();s["requests"].pop()
        with self.assertRaises(ValueError):self.validate(s)

    def test_summary_distinguishes_full_budget(self):
        a=self.validate(sample())
        a.update(workload="fixed32",startup_seconds=3.0)
        b=copy.deepcopy(a);b.update(trial=2,full_token_budget=False,generated_tokens=50,aggregate_tps=50)
        v=summarize([a,b])["fixed32"]["int4"]
        self.assertEqual(v["median_aggregate_tps"],57)
        self.assertEqual(v["median_full_budget_tps"],64)
        self.assertEqual(v["full_budget_trials"],1)
        self.assertFalse(v["all_full_token_budget"])


if __name__=="__main__":
    unittest.main()
