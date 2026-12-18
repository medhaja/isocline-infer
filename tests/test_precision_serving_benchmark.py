import json
import unittest
from benchmarks.benchmark_precision_serving import mode_env,parse_benchmark,verify_backend_log

def example():
    metrics=dict(accepted=64,completed=64,cancelled=0,failed=0,rejected=0,
                 generated_tokens=6400,outstanding_requests=0,ready=True,fatal_error=None,
                 scheduler=dict(prefix=dict(request_hit_rate=.98),kv=dict(decode_graphs=dict(
                     registry_capacity=12,max_context_padding_ratio=3.,
                     metadata_reuse_enabled=True,padded_enabled=True,profile_enabled=False,
                     greedy_replays=80,memory_at_init=dict(allocated_mib=100),
                     memory_current=dict(allocated_mib=110,peak_allocated_mib=130,peak_reserved_mib=150)))))
    delta=dict(captures=3,replays=80,fallbacks=20,padded_replays=10,real_rows=500,padding_rows=20)
    return ("Successful: 64/64 | Elapsed: 40.000s\nAggregate TPS: 160.00\n"
            "TTFT proxy: p50=1.000s p95=2.000s\n"
            "Completion latency: p50=10.000s p95=20.000s\n"
            "Client queue delay: p50=1.000s p95=3.000s\n"
            "Graph delta: "+json.dumps(delta)+"\nGraph coverage: 80.00%\n"
            "Final metrics: "+json.dumps(metrics)+"\nIdle ownership invariants: True\n")

class TestServingComparison(unittest.TestCase):
    def test_modes(self):
        for m in ("fp16","int8","int4"):
            env=mode_env({"ISOCLINE_INFER_WEIGHT_QUANTIZATION":"other","CUDA_LAUNCH_BLOCKING":"1"},m,"p.json")
            self.assertEqual(env["ISOCLINE_INFER_WEIGHT_QUANTIZATION"],m)
            self.assertEqual(env["ISOCLINE_INFER_INT8_BACKEND"],"adaptive" if m=="int8" else "reference")
            self.assertEqual(env["ISOCLINE_INFER_INT4_BACKEND"],"adaptive" if m=="int4" else "reference")
            self.assertNotIn("CUDA_LAUNCH_BLOCKING",env)
            self.assertEqual(env["ISOCLINE_INFER_MAX_CONTEXT_PADDING_RATIO"],"3")
    def test_good(self):
        x=parse_benchmark(example(),"int4",1)
        self.assertEqual(x["aggregate_tps"],160)
        self.assertEqual(x["graph_coverage_pct"],80)
        self.assertTrue(x["full_token_budget"])
    def test_partial_requests(self):
        with self.assertRaises(ValueError): parse_benchmark(example().replace("64/64","63/64"),"int4",1)
    def test_idle(self):
        with self.assertRaises(ValueError): parse_benchmark(example().replace("invariants: True","invariants: False"),"int4",1)
    def test_wrong_graph_config(self):
        with self.assertRaises(ValueError): parse_benchmark(example().replace('"registry_capacity": 12','"registry_capacity": 6'),"int4",1)
    def test_bad_token_accounting(self):
        with self.assertRaises(ValueError): parse_benchmark(example().replace("160.00","150.00"),"int4",1)
    def test_backend_confirmation(self):
        verify_backend_log("INT4 backend: adaptive; native modules: 168/168","int4",168)
        verify_backend_log("INT8 backend requested: adaptive; adaptive modules: 168/168","int8",168)
        verify_backend_log("Loading model.safetensors","fp16",168)
        with self.assertRaises(ValueError): verify_backend_log("INT4 backend: reference","int4",168)

if __name__=="__main__":
    unittest.main()
