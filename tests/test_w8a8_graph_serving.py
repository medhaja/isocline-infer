import json
import unittest
from benchmarks.run_linux_w8a8_graph_serving import qualified_plan,graph_widths,validate_activation
from isocline_infer.models.w8a8_decode_adaptive import (
    native_graph_allowed,native_capture,capture_enabled,parse_serving_plan)
from isocline_infer.models.w8a8_decode_adaptive import normalize_width_plan
from isocline_infer.models.w8a8_decode_selective import LAYERS

PLAN={b:dict(gate_up=[0] if b in (1,4) else [],down=[0,1]) for b in (1,4,16)}


def state(plan,widths):
    plan=normalize_width_plan(plan)
    return dict(mode="width_adaptive",layers={str(i):{f"{k}:{b}":1 for b in widths
                 for k,ids in plan[b].items() if i in ids} for i in range(LAYERS)})


class Guard(unittest.TestCase):
    def test_native_requires_exact_decode_and_context(self):
        for b in (1,4,16):
            self.assertTrue(native_graph_allowed((b,256),b,True,PLAN))
            self.assertTrue(native_graph_allowed((b,256,True),b,True,PLAN))
            self.assertFalse(native_graph_allowed((b,256),b,False,PLAN))
            for w in (64,128,512,1024,2048):
                self.assertFalse(native_graph_allowed((b,w),b,True,PLAN))
        for b in (2,8,32):
            self.assertFalse(native_graph_allowed((b,256),b,True,{b:{}}))
        self.assertFalse(native_graph_allowed((4,256),3,True,PLAN))
        self.assertFalse(native_graph_allowed((16,256),9,True,PLAN))

    def test_capture_scope_restored(self):
        self.assertFalse(capture_enabled())
        with self.assertRaises(RuntimeError):
            with native_capture():
                self.assertTrue(capture_enabled())
                with native_capture():
                    self.assertTrue(capture_enabled())
                raise RuntimeError()
        self.assertFalse(capture_enabled())

    def test_serving_plan_rejects_c32(self):
        self.assertEqual(parse_serving_plan(json.dumps(PLAN)),PLAN)
        for p in ({}, {"32":{"gate_up":[],"down":[1]}}, {"1":{"gate_up":[],"down":[]}},
                  {"1":{"gate_up":[],"down":[24]}}):
            with self.assertRaises(ValueError):
                parse_serving_plan(json.dumps(p))

    def test_graph_and_calls(self):
        g={"replays_by_key":{"1x256:greedy:w8a8":10,"4x256:w8a8":2,"32x256:greedy":100}}
        self.assertEqual(graph_widths(g),{1,4})
        self.assertEqual(validate_activation(state(PLAN,(1,4)),g,PLAN,required=(1,4)),[1,4])
        with self.assertRaises(ValueError):
            validate_activation(state(PLAN,(1,4,16)),g,PLAN)
        with self.assertRaises(ValueError):
            validate_activation(state(PLAN,(1,4)),g,PLAN,required=(1,4,16))
        for label in ("32x256:w8a8","4x512:w8a8","4x256:false:w8a8"):
            with self.assertRaises(ValueError):
                graph_widths({"replays_by_key":{label:1}})

    def test_gate_recomputed_and_c32_excluded(self):
        full={**PLAN,32:dict(gate_up=[],down=[1])}
        q={"plan":{str(b):p for b,p in full.items()},"results":{},"nll":{},"timings":{}}
        for b in full:
            k=str(b)
            a={"native":state(full,(b,))}
            q["results"][k]=dict(passed=True,checkpoints=1024,max_relative_rmse=.1,
                    min_cosine=.995,top1_mismatches=2,candidate_activation=a)
            q["nll"][k]=dict(reference=dict(tokens=992,nll=2.),
                             adaptive=dict(tokens=992,nll=2.01))
            q["timings"][k]=[dict(reference_before=dict(median_decode_step_ms=10.),
                    reference_after=dict(median_decode_step_ms=10.),
                    adaptive=dict(median_decode_step_ms=9.,activation=a)) for _ in range(2)]
        self.assertEqual(qualified_plan(q),PLAN)
        q["timings"]["16"][0]["adaptive"]["median_decode_step_ms"]=10./1.019
        with self.assertRaises(ValueError):
            qualified_plan(q)


if __name__=="__main__":
    unittest.main()
