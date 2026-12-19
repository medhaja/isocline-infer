"""Host-only tests for fixed-workload planning, qualification and trace analysis."""
import unittest
import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch
from benchmarks.v3_m1_metrics import (
    compare_modes, interval_union, kernel_summary, parse_case, prefill_ranges,
    summarize, validate_case,
)
from benchmarks.benchmark_v3_m1_baseline import (
    digest, graph_delta, prompt_ids, run_trial, summarize_trials,
)


def sample(*, replays=0, captures=0, digest="same", wall=10.0, greedy=None):
    return dict(prefill_wall_ms=wall, prefill_cuda_span_ms=wall/2,
                decode_wall_ms=wall, decode_cuda_span_ms=wall/2,
                allocated_before_mib=100, peak_allocated_mib=120,
                peak_reserved_mib=140, token_digest=digest,
                graph=dict(captures=captures,replays=replays,
                           greedy_replays=replays if greedy is None else greedy))


class TestV3M1Baseline(unittest.TestCase):
    def setUp(self):
        self.cfg=dict(max_running_requests=4,max_prompt_tokens=1400,
                      max_output_tokens=64,num_blocks=384,block_size=16,
                      max_batched_tokens=256,prefill_chunk_size=128)

    def test_parse(self):
        self.assertEqual(parse_case("4x384"), (4,384))
        for invalid in ("0x128","4x0","-1x128","4,128","4x128x1"):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                parse_case(invalid)

    def test_budget_and_chunks(self):
        self.assertEqual(validate_case(4,384,16,self.cfg,512),
                         [(i,i+64) for i in range(0,384,64)])
        for case in [(5,128,16),(4,500,16),(1,1,16),(1,128,64)]:
            with self.subTest(case=case), self.assertRaises(ValueError):
                validate_case(*case,self.cfg,512)

    def test_pool_budget(self):
        with self.assertRaises(ValueError):
            validate_case(4,384,16,dict(self.cfg,num_blocks=90),512)

    def test_no_single_token_prefill(self):
        self.assertEqual(prefill_ranges(129,128), [(0,127),(127,129)])
        with self.assertRaises(ValueError):
            prefill_ranges(3,2)

    def test_deterministic_valid_prompts(self):
        a=prompt_ids(4,128,151936,42)
        self.assertEqual(a,prompt_ids(4,128,151936,42))
        self.assertNotEqual(a,prompt_ids(4,128,151936,43))
        self.assertTrue(all(0<=x<151936 for row in a for x in row))
        self.assertEqual(len(a),4)
        self.assertTrue(all(len(row)==128 for row in a))
        self.assertEqual(digest(a),digest(prompt_ids(4,128,151936,42)))

    def test_quantiles(self):
        self.assertEqual(summarize([3,1,2]),dict(median=2,minimum=1,maximum=3,p95_nearest_rank=3))
        for invalid in ([],[float("nan")],[-1]):
            with self.assertRaises(ValueError):
                summarize(invalid)

    def test_graph_delta(self):
        self.assertEqual(graph_delta((4,50,49),(4,66,65)),
                         dict(captures=0,replays=16,greedy_replays=16))

    def test_qualified_speedup(self):
        eager=summarize_trials([sample(),sample()],4,128,16,"eager")
        graph=summarize_trials([sample(replays=16,wall=5),sample(replays=16,wall=5)],4,128,16,"graph")
        self.assertEqual(graph["decode_tokens_per_s"],12800)
        self.assertEqual(compare_modes(eager,graph)["decode_speedup"],2)
        self.assertTrue(compare_modes(eager,graph)["qualified"])

    def test_graph_rejects_capture_fallback_or_non_greedy(self):
        for bad in (sample(replays=16,captures=1),sample(replays=15),sample(replays=16,greedy=15)):
            with self.subTest(bad=bad):
                row=summarize_trials([sample(replays=16),bad],1,128,16,"graph")
                self.assertFalse(row["valid"])

    def test_repeat_and_mode_token_parity(self):
        a=summarize_trials([sample(),sample(digest="other")],1,128,16,"eager")
        self.assertFalse(a["valid"])
        b=summarize_trials([sample(),sample()],1,128,16,"eager")
        c=summarize_trials([sample(replays=16,digest="other")]*2,1,128,16,"graph")
        self.assertEqual(compare_modes(b,c)["reason"],"eager_graph_token_mismatch")
        self.assertEqual(compare_modes(a,c)["reason"],"invalid_timing_or_repeat_parity")

    def test_mocked_complete_trial(self):
        # Exercise both stage loops and allocator cleanup without importing CUDA.
        class FakeBatchItem:
            def __init__(self,state,token_ids):
                self.state=state
                self.token_ids=token_ids
        class Output:
            def __init__(self,ids):self.ids=ids
            def tolist(self):return self.ids
        class Executor:
            def __init__(self):
                self.failed=False
                self.decode_graphs=None
                self.model=SimpleNamespace(config=SimpleNamespace(vocab_size=100))
                self.cache=SimpleNamespace(num_blocks=8,allocator=SimpleNamespace(
                    num_free=8,check_invariants=Mock()))
                self.calls=[]
                self.released=[]
            def create_request(self,name):
                return SimpleNamespace(request_id=name,length=0,closed=False)
            def execute_batch(self,items,greedy=False):
                assert greedy
                self.calls.append([list(item.token_ids) for item in items])
                for item in items:item.state.length+=len(item.token_ids)
                return Output([item.token_ids[-1]+1 for item in items])
            def release_request(self,state):
                self.released.append(state)
                state.closed=True
            def clear_prefix_cache(self):pass
        class Event:
            def __init__(self,enable_timing):assert enable_timing
            def record(self):pass
            def synchronize(self):pass
            def elapsed_time(self,other):return 2.0
        torch=SimpleNamespace(cuda=SimpleNamespace(
            Event=Event,synchronize=Mock(),reset_peak_memory_stats=Mock(),
            memory_allocated=lambda:10*2**20,max_memory_allocated=lambda:20*2**20,
            max_memory_reserved=lambda:30*2**20))
        ex=Executor()
        with patch.dict(sys.modules,{"isocline_infer.engine.batch":SimpleNamespace(BatchItem=FakeBatchItem)}):
            trial=run_trial(torch,ex,[[1,2,3,4],[5,6,7,8]],[(0,2),(2,4)],2)
        self.assertEqual(ex.calls,[[[1,2],[5,6]],[[3,4],[7,8]],[[5],[9]],[[6],[10]]])
        self.assertEqual(trial["token_digest"],digest([[5,6,7],[9,10,11]]))
        self.assertEqual(trial["graph"],dict(captures=0,replays=0,greedy_replays=0))
        self.assertEqual(trial["peak_allocated_mib"],20)
        self.assertTrue(all(s.closed and s.length==6 for s in ex.released))
        ex.cache.allocator.check_invariants.assert_called_once()

    def test_interval_union(self):
        self.assertEqual(interval_union([(0,5),(2,8),(10,12),(11,13)]),11)
        self.assertEqual(interval_union([]),0)
        self.assertEqual(interval_union([(0,10),(2,3)]),10)

    def test_kernel_summary(self):
        trace={"traceEvents":[
            dict(ph="X",cat="kernel",name="a",ts=0,dur=10),
            dict(ph="X",cat="kernel",name="b",ts=5,dur=10),
            dict(ph="X",cat="kernel",name="a",ts=20,dur=5),
            dict(ph="X",cat="cpu_op",name="ignore",ts=0,dur=500),
            dict(ph="X",cat="kernel",name="invalid",ts=0,dur=-1),
            dict(ph="X",cat=None,name="invalid",ts=0,dur=10),
            None,
        ]}
        m=kernel_summary(trace)
        self.assertEqual(m["kernel_count"],3)
        self.assertEqual(m["distinct_names"],2)
        self.assertEqual(m["summed_kernel_us"],25)
        self.assertEqual(m["kernel_interval_union_us"],20)
        self.assertEqual(m["kernel_window_us"],25)
        self.assertEqual(m["kernel_window_coverage_pct"],80)
        self.assertEqual(m["top_kernels"][0]["name"],"a")
        self.assertEqual(m["top_kernels"][0]["calls"],2)
        self.assertIsNone(kernel_summary({"traceEvents":[]})["kernel_window_coverage_pct"])


if __name__=="__main__":
    unittest.main()
