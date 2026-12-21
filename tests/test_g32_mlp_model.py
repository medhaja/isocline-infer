import unittest
from copy import deepcopy
from isocline_infer.models.w4a8_mlp_policy import GATE,DOWN,select,expected_calls
from benchmarks.run_linux_g32_mlp_model import measured,check_calls,quality,timing_gate

try:
    import torch
except ImportError:
    torch=None


class Policy(unittest.TestCase):
    def test_exact_shapes(self):
        for m in (1,2,3,5,8,15,17,31,33,128,512):
            self.assertFalse(expected_calls("both",m))
        self.assertEqual(expected_calls("both",4),{"gate_up:4","down:4"})
        self.assertEqual(expected_calls("both",16),{"gate_up:16","down:16"})
        self.assertEqual(expected_calls("both",32),{"down:32"})
        self.assertFalse(expected_calls("off",4))
        self.assertIsNone(select("gate_up",4,"both",896,896))
        self.assertRaises(ValueError,select,"gate_up",4,"invalid",896,9728)

    def test_layer_call_gate(self):
        state={"mode":"both","layers":{str(i):{"gate_up:4":2,"down:4":2} for i in range(24)}}
        self.assertTrue(check_calls(state,"both",4))
        del state["layers"]["23"]["down:4"]
        self.assertFalse(check_calls(state,"both",4))

    def test_proof_recomputed(self):
        for kind,m,variant,name,controls in (
            ("gate_up",16,GATE[16],"mma_w4_n1_m1",("fp16","ref","w8")),
            ("down",32,DOWN[32],"mma_w4_m2_s8",("fp16","seq"))):
            k,n=(896,9728) if kind=="gate_up" else (4864,896)
            row=dict(status="ok",variant=variant,kernel_exact=True,exact_full_panels=[True,True],
                     exact_oracle_panels=[True,True],exact_partition_oracle=[True,True],
                     reassociation_passed=True,timing={"median_ms":1.})
            sweep={"candidates":{name:row}}
            for c in controls:
                for suffix in ("before","after"):
                    sweep[c+"_"+suffix]={"median_ms":2.,"samples_ms":[2.]}
            key=f"{kind}:{m}:g32"
            q={"results":{key:dict(kind=kind,M=m,K=k,N=n,group_size=32,sweeps=[sweep,deepcopy(sweep)])}}
            self.assertTrue(measured(q,kind,m))
            q["results"][key]["sweeps"][1][controls[0]+"_after"]["median_ms"]=3.
            self.assertFalse(measured(q,kind,m))

    def test_quality_and_timing(self):
        r=dict(checkpoints=1024,exact_logit_rows=1024,max_abs_error=0,max_relative_rmse=.12,
               min_cosine=.995,top1_mismatches=0)
        self.assertTrue(quality(r,"both",1))
        self.assertTrue(quality(r,"both",4))
        r["exact_logit_rows"]=1023
        self.assertFalse(quality(r,"both",1))
        r["top1_mismatches"]=154
        self.assertFalse(quality(r,"both",4))
        self.assertTrue(timing_gate(10,10.1,9)["passed"])
        self.assertFalse(timing_gate(10,11,8)["passed"])
        self.assertFalse(timing_gate(10,10,9.9)["passed"])


@unittest.skipUnless(torch is not None and torch.cuda.is_available()
    and torch.cuda.get_device_capability(0)==(8,6),"SM86 required")
class GPU(unittest.TestCase):
    def test_quantized_mlp_dispatch_and_graph(self):
        from isocline_infer.models.mlp import SwiGLU
        from isocline_infer.models.w8a8_model import PackedW8A8GateUp,AdaptiveW8A8Linear
        from isocline_infer.models.w4a8_mlp_model import MLPDispatch,quantize
        from isocline_infer.kernels.w4a8_g32_native import pack_weights
        torch.manual_seed(34)
        with torch.no_grad():
            m=SwiGLU().cuda().half().eval().requires_grad_(False)
            m.w8a8_gate_up=PackedW8A8GateUp(m.gate_proj,m.up_proj,torch.ones(896,device="cuda"))
            m.down_proj=AdaptiveW8A8Linear(m.down_proj,"down",torch.ones(4864,device="cuda"))
            keys=set(m.state_dict())
            def packed(w,inv):
                p,s,e=quantize(w,inv,torch.ones_like(inv))
                self.assertGreaterEqual(e,0)
                self.assertLess(e,.1)
                return pack_weights(p,s)
            g=packed(torch.cat((m.gate_proj.weight,m.up_proj.weight)),m.w8a8_gate_up.w8a8_inverse)
            d=packed(m.down_proj.weight,m.down_proj.w8a8_inverse)
            m.w4a8_mlp=MLPDispatch(0,m,g,d)
            self.assertEqual(set(m.state_dict()),keys)
            x=torch.randn(4,896,device="cuda",dtype=torch.float16)
            fallback=m(x)
            m.w4a8_mlp.mode="both"
            y=m(x)
            self.assertEqual(tuple(y.shape),(4,896))
            self.assertTrue(torch.isfinite(y).all().item())
            self.assertEqual(set(m.w4a8_mlp.calls),{"gate_up:4","down:4"})
            # Warm before capture, then check exact deterministic graph replay.
            m(x)
            torch.cuda.synchronize()
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out=m(x)
            graph.replay()
            torch.cuda.synchronize()
            self.assertTrue(torch.equal(y,out))
            del graph,out
            self.assertIsNone(m.w4a8_mlp(x[:1],m))
            # Cache invalidates on version changes, even with unchanged values.
            m.gate_proj.weight.add_(0)
            self.assertIsNone(m.w4a8_mlp(x,m))
            self.assertTrue(torch.equal(fallback,m(x)))


if __name__=="__main__":
    unittest.main()
