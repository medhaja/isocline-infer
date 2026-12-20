import unittest
from isocline_infer.models.w4a8_policy import select_native_variant,expected_shapes
from benchmarks.run_linux_native_w4a8_model import candidate_quality,candidate_nll,check_calls,measurement

try:
    import torch
    import triton
except ImportError:
    torch=None


class Policy(unittest.TestCase):
    def test_exact_geometry_and_modes(self):
        self.assertEqual(select_native_variant("head",1,896,151936,"head"),(4,2))
        self.assertEqual(select_native_variant("head",32,896,151936,"head_gate"),(4,2,2))
        self.assertEqual(select_native_variant("gate_up",32,896,9728,"gate"),(4,1,2))
        for m in (2,4,8,17,31,33,128,4096):
            self.assertIsNone(select_native_variant("head",m,896,151936,"head_gate"))
        for mode in ("off","gate"):
            self.assertIsNone(select_native_variant("head",32,896,151936,mode))
        self.assertIsNone(select_native_variant("gate_up",32,896,9728,"head"))
        self.assertIsNone(select_native_variant("head",32,1024,151936,"head"))
        self.assertEqual(expected_shapes("head_gate",32),{"head:32","gate_up:32"})
        self.assertEqual(expected_shapes("head_gate",4),set())
        with self.assertRaises(ValueError):
            select_native_variant("head",32,896,151936,"unknown")

    def test_quality_and_activation(self):
        good=dict(checkpoints=1024,max_relative_rmse=.14,min_cosine=.991,
                  top1_mismatches=100,exact_logit_rows=0,max_abs_error=1)
        self.assertTrue(candidate_quality(good,"head",32))
        self.assertFalse(candidate_quality(good,"gate",16))
        self.assertFalse(candidate_quality(dict(good,top1_mismatches=154),"head",32))
        self.assertFalse(candidate_quality(dict(good,max_relative_rmse=.151),"head",32))
        self.assertTrue(candidate_quality(dict(good,exact_logit_rows=1024,max_abs_error=0,
                                              top1_mismatches=0),"off",4))
        self.assertTrue(candidate_nll(dict(tokens=992,nll=3),dict(tokens=992,nll=3.09)))
        self.assertFalse(candidate_nll(dict(tokens=992,nll=3),dict(tokens=992,nll=3.11)))
        self.assertFalse(candidate_nll(dict(tokens=992,nll=3),dict(tokens=991,nll=3)))
        self.assertTrue(check_calls(dict(mode="gate",host_calls=24,calls_by_shape={"gate_up:32":24}),"gate",32))
        self.assertFalse(check_calls(dict(mode="head_gate",host_calls=24,calls_by_shape={"gate_up:32":24}),"head_gate",32))

    def test_kernel_gate_preserves_v1_drift(self):
        def timing(x): return dict(median_ms=x,samples_ms=[x]*3)
        row=dict(status="ok",kernel_exact=True,exact_full_panels=[True,True],
                 exact_oracle_panels=[True,True],variant=[4,2,2],timing=timing(.32))
        sweep=dict(candidates={"w4_n2_m2":row},w8_before=timing(.47),w8_after=timing(.47),
                   v1_before=timing(.9),v1_after=timing(1.05),
                   v2_before=timing(.52),v2_after=timing(.52))
        q=dict(results={"head:32:g64":dict(kind="head",M=32,K=896,N=151936,
                         group_size=64,sweeps=[sweep,sweep])})
        self.assertFalse(measurement(q,"head",32))
        self.assertTrue(measurement(q,"head",32,strict=False))
        sweep["v1_after"]=timing(.9)
        self.assertTrue(measurement(q,"head",32))
        row["exact_full_panels"]=[True,False]
        self.assertFalse(measurement(q,"head",32))


@unittest.skipIf(torch is None,"PyTorch/Triton unavailable")
class GPU(unittest.TestCase):
    def setUp(self):
        if not torch.cuda.is_available() or torch.cuda.get_device_capability(0)!=(8,6):
            self.skipTest("SM86 required")
        torch.manual_seed(812)

    def test_gate_up_cache_dispatch_and_fallback(self):
        from torch import nn
        from isocline_infer.models.w8a8_model import PackedW8A8GateUp
        from isocline_infer.models.w4a8_model import PackedW4A8Cache
        from isocline_infer.kernels.w4a8_native import linear
        from isocline_infer.kernels.w8a8_triton import packed_swiglu
        gate=nn.Linear(896,4864,bias=False,device="cuda",dtype=torch.float16).eval().requires_grad_(False)
        up=nn.Linear(896,4864,bias=False,device="cuda",dtype=torch.float16).eval().requires_grad_(False)
        scale=torch.rand(896,device="cuda")+.3
        with torch.no_grad():
            packed=PackedW8A8GateUp(gate,up,scale)
            x=torch.randn(32,896,device="cuda",dtype=torch.float16)
            x16=x[:16]
            ref=packed(x,gate,up)
            ref16=packed(x16,gate,up)
            keys=set(packed.state_dict())
            cache=PackedW4A8Cache("gate_up",torch.cat((gate.weight,up.weight)),packed.w8a8_inverse)
            packed.w4a8_cache=cache
            self.assertEqual(set(packed.state_dict()),keys)
            self.assertTrue(torch.equal(packed(x,gate,up),ref))
            cache.mode="head_gate"
            expected=packed_swiglu(linear(x,cache.packed,cache.scales,group_size=64,
                                       variant=(4,1,2),inverse_scale=packed.w8a8_inverse))
            self.assertTrue(torch.equal(packed(x,gate,up),expected))
            self.assertEqual(dict(cache.calls),{"gate_up:32":1})
            self.assertTrue(torch.equal(packed(x16,gate,up),ref16))
            cache.mode="off"
            self.assertTrue(torch.equal(packed(x,gate,up),ref))
            cache.mode="gate"
            # Replacing calibrated scale invalidates native cache dispatch.
            packed.w8a8_inverse=packed.w8a8_inverse.clone()
            self.assertTrue(torch.equal(packed(x,gate,up),ref))
            self.assertEqual(dict(cache.calls),{"gate_up:32":1})


if __name__=="__main__":
    unittest.main()
