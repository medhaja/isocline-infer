import unittest
from unittest.mock import patch

from benchmarks.run_linux_native_w4a8_model import measurement_g32,qualification_scope
from isocline_infer.models.w4a8_policy import G32_TILES,GEOMETRY,select_g32_variant

try:
    import torch
    import triton
except ImportError:
    torch=None


class Policy(unittest.TestCase):
    def test_dispatch_exact_shape_and_width(self):
        for m,variant in G32_TILES.items():
            self.assertEqual(select_g32_variant("head",m,896,151936,"head"),variant)
        for m in (2,4,8,17,31,33):
            self.assertIsNone(select_g32_variant("head",m,896,151936,"head"))
        for mode in ("off","gate","head_gate"):
            self.assertIsNone(select_g32_variant("head",32,896,151936,mode))
        self.assertIsNone(select_g32_variant("head",32,896,151968,"head"))
        self.assertIsNone(select_g32_variant("gate_up",32,896,9728,"head"))

    def test_proof_gate(self):
        def timing(x): return dict(median_ms=x,samples_ms=[x]*3)
        e,w,n,mt=G32_TILES[32]
        row=dict(variant=[e,w,n,mt],status="ok",kernel_exact=True,
                 exact_full_panels=[True,True],exact_oracle_panels=[True,True],
                 timing=timing(.4))
        sweep=dict(candidates={f"{e}_w{w}_n{n}_m{mt}":row},
                   w8_before=timing(.48),w8_after=timing(.48),
                   ref_before=timing(1.0),ref_after=timing(1.0))
        proof=dict(complete=True,results={"head:32:g32":dict(kind="head",M=32,K=896,N=151936,
                    group_size=32,sweeps=[sweep,sweep])})
        self.assertTrue(measurement_g32(proof,32))
        sweep["w8_after"]=timing(.6)
        self.assertFalse(measurement_g32(proof,32))
        sweep["w8_after"]=timing(.48)
        row["exact_oracle_panels"]=[True,False]
        self.assertFalse(measurement_g32(proof,32))
        row["exact_oracle_panels"]=[True,True]
        row["timing"]=timing(.47)
        self.assertFalse(measurement_g32(proof,32))
        self.assertFalse(measurement_g32(proof,16))
        self.assertEqual(qualification_scope(32,False,True), (("head",),{"head":True},"native_g32"))
        self.assertEqual(qualification_scope(32,True), (("head",),{"head":False},"triton_reference"))


@unittest.skipIf(torch is None,"PyTorch/Triton unavailable")
class GPU(unittest.TestCase):
    def setUp(self):
        if not torch.cuda.is_available() or torch.cuda.get_device_capability(0)!=(8,6):
            self.skipTest("SM86 required")
        torch.manual_seed(421)
        torch.backends.cuda.matmul.allow_tf32=False

    def test_balanced_calibration_and_dispatch(self):
        from isocline_infer.models.w4a8_calibration import quantize_hessian_w4
        from isocline_infer.models.w4a8_model import PackedW4A8Cache
        from isocline_infer.kernels.w8a8_triton import quantize_weights,quantize_activations
        from isocline_infer.kernels.w4a8_triton import quantize_weights as old,unpack_weights
        from benchmarks.run_real_w4a8 import packed_reference
        from benchmarks.run_real_w8a8_gemm import bitwise
        with torch.no_grad():
            raw=torch.randn(72,128,device="cuda",dtype=torch.float16)
            raw[0].zero_()
            inv=torch.rand(128,device="cuda")+.2
            q8,s8=quantize_weights(raw,input_scale=inv.reciprocal())
            x=torch.randn(256,128,device="cuda",dtype=torch.float16)
            a,sa=quantize_activations(x,inv)
            z=a.float()*sa[:,None]
            h=z.T@z/len(z)
            p,s,r=quantize_hessian_w4(raw,q8,s8,inv,h,row_chunk=19,
                                      group_size=32,covariance_mix=.25)
            p0,s0=old(raw,group_size=32,input_scale=inv.reciprocal())
            blend=h*.25+torch.eye(128,device="cuda")*(h.diagonal().mean()*.75)
            target=q8.float()*s8[:,None]
            def loss(px,sx):
                error=target-(unpack_weights(px).float().reshape(72,4,32)*sx.T.unsqueeze(-1)).reshape_as(target)
                return ((error@blend)*error).sum(-1)
            self.assertTrue(bool((loss(p,s)<=loss(p0,s0)+1e-4).all().item()))
            self.assertLessEqual(r["selected_loss"],r["baseline_loss"])
            self.assertEqual(r["group_size"],32)
            self.assertEqual(r["covariance_mix"],.25)
            self.assertEqual(p.shape,(72,64))
            self.assertEqual(s.shape,(4,72))
            # Use small synthetic measured geometry for fast cache-level exercise.
            # Real-model runner enforces the original Qwen geometry.
            with patch.dict(GEOMETRY,{"head":(128,72)}):
                cache=PackedW4A8Cache("head",raw,inv,prequantized=(p,s),
                                      group_size=32,native_g32=True)
                self.assertIsNone(cache.scales)
                self.assertEqual(cache.packed.numel()*cache.packed.element_size(),72*128*5//8)
                self.assertEqual(set(cache.state_dict()),set())
                self.assertIsNone(cache(x[:1],inv))
                cache.mode="head"
                idx=torch.arange(72,device="cuda")
                for m in (1,16,32):
                    y=cache(x[:m],inv)
                    self.assertTrue(bitwise(torch,y,packed_reference(torch,x[:m],p,s,32,inv,idx)))
                self.assertIsNone(cache(x[:4],inv))
                self.assertIsNone(cache(x[:1],inv.clone()))
                self.assertEqual(set(cache.calls),{"head:1","head:16","head:32"})
                cache.mode="off"
                self.assertIsNone(cache(x[:1],inv))
            with self.assertRaises(ValueError):
                quantize_hessian_w4(raw,q8,s8,inv,h,group_size=32,covariance_mix=1.1)


if __name__=="__main__":
    unittest.main()
