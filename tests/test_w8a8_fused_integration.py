import unittest
from benchmarks.run_linux_fused_w8a8_ablation import activation,overrides,parity_gate,FLAG
from isocline_infer.models.w8a8_policy import select_fused_gate_up_tile

try:
    import torch
    import triton
except ImportError:
    torch=None


class IntegrationPolicy(unittest.TestCase):
    def test_measured_tiles_only(self):
        for m in (1,4,8,9,15,17,31,33,2048,4095,4097):
            self.assertIsNone(select_fused_gate_up_tile(m))
        self.assertEqual(select_fused_gate_up_tile(32),(16,128,64,4,2))
        self.assertEqual(select_fused_gate_up_tile(4096),(64,64,64,4,3))
    def test_single_factor(self):
        ref=overrides("reference_before")
        cand=overrides("fused")
        self.assertEqual({k for k in ref if ref[k]!=cand[k]},{FLAG})
        self.assertEqual(ref[FLAG],"0")
        self.assertEqual(cand[FLAG],"1")
        self.assertEqual(ref,overrides("reference_after"))
    def test_activation(self):
        ref=dict(head_calls=3,gate_up_calls=10,down_calls=4)
        self.assertTrue(activation(ref,False))
        self.assertFalse(activation(ref,True))
        counts=dict(ref,fused_gate_up_calls=3,fused_gate_up_m32_calls=2,fused_gate_up_m4096_calls=1)
        self.assertTrue(activation(counts,True,required_shapes=(32,4096)))
        self.assertFalse(activation(counts,False))
        self.assertFalse(activation(counts,True,required_shapes=(16,)))
        self.assertFalse(activation(dict(counts,fused_gate_up_calls=4),True))
        self.assertFalse(activation(dict(counts,fused_gate_up_m2048_calls=1),True))
    def test_exact_gate(self):
        row=dict(checkpoints=1024,exact_logit_rows=1024,max_abs_error=0,top1_mismatches=0)
        self.assertTrue(parity_gate(row,1024))
        self.assertFalse(parity_gate(dict(row,exact_logit_rows=1023),1024))
        self.assertFalse(parity_gate(dict(row,max_abs_error=.001),1024))


@unittest.skipIf(torch is None,"PyTorch/Triton unavailable")
class IntegrationGPU(unittest.TestCase):
    def test_dispatch_and_stale_weight(self):
        if not torch.cuda.is_available() or torch.cuda.get_device_capability(0)!=(8,6):
            self.skipTest("SM86 required")
        from isocline_infer.models.w8a8_model import PackedW8A8GateUp,reset_stats,stats
        torch.manual_seed(41)
        gate=torch.nn.Linear(896,4864,bias=False,device="cuda",dtype=torch.float16).eval().requires_grad_(False)
        up=torch.nn.Linear(896,4864,bias=False,device="cuda",dtype=torch.float16).eval().requires_grad_(False)
        scales=torch.linspace(.5,2.,896,device="cuda")
        wrapper=PackedW8A8GateUp(gate,up,scales)
        with torch.inference_mode():
            for m in (8,16,32,128,2048):
                x=torch.randn(m,896,device="cuda",dtype=torch.float16)
                wrapper.fused=False
                expected=wrapper(x,gate,up)
                wrapper.fused=True
                reset_stats()
                actual=wrapper(x,gate,up)
                self.assertTrue(torch.equal(expected,actual))
                count=stats()
                self.assertEqual(count["gate_up_calls"],1)
                self.assertEqual(count.get("fused_gate_up_calls",0),int(select_fused_gate_up_tile(m) is not None))
        with torch.no_grad():
            gate.weight.add_(.01)
        with torch.inference_mode():
            reset_stats()
            self.assertIsNone(wrapper(torch.randn(32,896,device="cuda",dtype=torch.float16),gate,up))
            self.assertEqual(stats(),{})
