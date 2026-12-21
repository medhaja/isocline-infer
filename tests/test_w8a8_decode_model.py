import unittest
from copy import deepcopy
from isocline_infer.models.w8a8_decode_policy import SMALL_GATE,NATIVE_DOWN,select,expected_calls
from benchmarks.run_linux_w8a8_decode_model import control_gain,proof_case,check_calls,quality

try:
    import torch
    import triton
except ImportError:
    torch=None


class Policy(unittest.TestCase):
    def test_dispatch(self):
        for m in (1,4):
            self.assertEqual(expected_calls("both",m),{f"gate_up:{m}",f"down:{m}"})
        for m in (16,32):
            self.assertEqual(expected_calls("both",m),{f"down:{m}"})
        for m in (2,3,5,8,17,31,33,128,4096):
            self.assertFalse(expected_calls("both",m))
        self.assertIsNone(select("down",32,896,4864,"both"))
        self.assertRaises(ValueError,select,"down",32,4864,896,"bad")

    def test_proof(self):
        controls={}
        for c in ("fp16","w8","w8_extra"):
            ms=2. if c=="fp16" else 1.7
            for suffix in ("before","after"):
                controls[c+"_"+suffix]={"median_ms":ms,"samples_ms":[ms]}
        row=dict(status="ok",variant=NATIVE_DOWN[32],exact_panels=[True,True],
                 exact_oracle=[True,True],timing={"median_ms":1.})
        sweep=dict(controls,candidates={"mma_w2_m2_s8":row})
        q=dict(complete=True,results={"down:32":dict(kind="down",M=32,K=4864,N=896,
            active_control="fp16",sweeps=[sweep,deepcopy(sweep)])})
        self.assertTrue(proof_case(q,"down",32))
        q["results"]["down:32"]["sweeps"][1]["w8_after"]["median_ms"]=3.
        self.assertFalse(proof_case(q,"down",32))
        gs=dict(controls,candidates={"sample":row})
        q["results"]["gate_up:4"]=dict(kind="gate_up",M=4,K=896,N=9728,active_control="fp16",
            reference_tiles=[(16,64,128,4,2),SMALL_GATE[4]],sweeps=[gs,deepcopy(gs)])
        self.assertTrue(proof_case(q,"gate_up",4))
        gs["w8_extra_after"]["median_ms"]=2.1
        self.assertFalse(proof_case(q,"gate_up",4))

    def test_layer_accounting(self):
        s={"mode":"both","layers":{str(i):{"gate_up:1":5,"down:1":5} for i in range(24)}}
        self.assertTrue(check_calls(s,"both",1))
        s["layers"]["23"].pop("down:1")
        self.assertFalse(check_calls(s,"both",1))

    def test_quality(self):
        r=dict(checkpoints=1024,max_relative_rmse=.08,min_cosine=.996,top1_mismatches=50,
               exact_logit_rows=0,max_abs_error=.3)
        self.assertTrue(quality(r,"both",4))
        self.assertFalse(quality(r,"off",4))
        r["min_cosine"]=.98
        self.assertFalse(quality(r,"both",4))


@unittest.skipIf(torch is None,"PyTorch/Triton unavailable")
class GPU(unittest.TestCase):
    def setUp(self):
        if not torch.cuda.is_available() or torch.cuda.get_device_capability(0)!=(8,6):
            self.skipTest("SM86 required")
        torch.manual_seed(71)
        torch.backends.cuda.matmul.allow_tf32=False

    def test_hybrid_forward_graph_and_fallback(self):
        from isocline_infer.models.mlp import SwiGLU
        from isocline_infer.models.w8a8_model import PackedW8A8GateUp,AdaptiveW8A8Linear
        from isocline_infer.models.w8a8_decode_model import DecodeStage
        from isocline_infer.kernels.w8a8_triton import linear,packed_swiglu
        from benchmarks.run_real_w8a8_gemm import bitwise
        with torch.no_grad():
            m=SwiGLU().cuda().half().eval().requires_grad_(False)
            m.w8a8_gate_up=PackedW8A8GateUp(m.gate_proj,m.up_proj,torch.ones(896,device="cuda"))
            m.down_proj=AdaptiveW8A8Linear(m.down_proj,"down",torch.ones(4864,device="cuda"))
            keys=set(m.state_dict())
            g,d=m.w8a8_gate_up,m.down_proj
            gc=DecodeStage("gate_up",g,(m.gate_proj.weight,m.up_proj.weight))
            dc=DecodeStage("down",d,(d.weight,))
            g.w8a8_decode_cache=gc
            d.w8a8_decode_cache=dc
            self.assertEqual(set(m.state_dict()),keys)
            x=torch.randn(4,896,device="cuda",dtype=torch.float16)
            control=m(x)
            gc.mode=dc.mode="both"
            def expected(x):
                a=packed_swiglu(linear(x,g.w8a8_weight,g.w8a8_scales,tile=SMALL_GATE[4],
                                        inverse_scale=g.w8a8_inverse))
                return linear(a,d.w8a8_weight,d.w8a8_scales,tile=(16,128,128,4,2),inverse_scale=d.w8a8_inverse)
            self.assertTrue(bitwise(torch,m(x),expected(x)))
            self.assertEqual(set(gc.calls),{"gate_up:4"})
            self.assertEqual(set(dc.calls),{"down:4"})
            self.assertIsNone(gc(x[:2],g,(m.gate_proj.weight,m.up_proj.weight)))
            stream=torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                m(x)
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph,stream=stream):
                out=m(x)
            graph.replay()
            torch.cuda.synchronize()
            self.assertTrue(bitwise(torch,out,expected(x)))
            del graph,out
            gc.mode=dc.mode="off"
            self.assertTrue(bitwise(torch,m(x),control))
            gc.mode=dc.mode="both"
            m.gate_proj.weight.add_(0)
            self.assertIsNone(gc(x,g,(m.gate_proj.weight,m.up_proj.weight)))
            d.weight.add_(0)
            self.assertIsNone(dc(torch.ones(4,4864,device="cuda",dtype=torch.float16),d,(d.weight,)))


if __name__=="__main__":
    unittest.main()
