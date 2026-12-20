import unittest
from isocline_infer.models.w4a8_calibration import calibration_ids_hash

try:
    import torch
    import triton
except ImportError:
    torch=None


class Policy(unittest.TestCase):
    def test_calibration_hash_deterministic(self):
        self.assertEqual(calibration_ids_hash([[1,2],[3]]),calibration_ids_hash([[1,2],[3]]))
        self.assertNotEqual(calibration_ids_hash([[1,2],[3]]),calibration_ids_hash([[3],[1,2]]))


@unittest.skipIf(torch is None,"PyTorch/Triton unavailable")
class GPU(unittest.TestCase):
    def setUp(self):
        if not torch.cuda.is_available() or torch.cuda.get_device_capability(0)!=(8,6):
            self.skipTest("SM86 required")
        torch.manual_seed(471)
        torch.backends.cuda.matmul.allow_tf32=False

    def test_covariance_factor(self):
        from isocline_infer.models.w4a8_calibration import prepare_hessian
        z=torch.randn(128,64,device="cuda")
        h=z.T@z/128
        normalized,u=prepare_hessian(h,64,"cuda")
        hd=normalized.clone()
        hd.diagonal().add_((normalized.diagonal().mean()*.01).clamp_min(1e-6))
        self.assertTrue(torch.allclose(u.T@u,torch.linalg.inv(hd),rtol=1e-3,atol=1e-4))
        with self.assertRaises(ValueError):
            prepare_hessian(h[:63],64,"cuda")
        bad=h.clone()
        bad[0,1]+=10
        with self.assertRaises(ValueError):
            prepare_hessian(bad,64,"cuda")

    def test_calibrated_objective_and_native_math(self):
        from isocline_infer.models.w4a8_calibration import quantize_hessian_w4
        from isocline_infer.kernels.w8a8_triton import quantize_weights,quantize_activations
        from isocline_infer.kernels.w4a8_triton import quantize_weights as old,unpack_weights
        from isocline_infer.kernels.w4a8_native import pack_weights,linear
        from benchmarks.run_real_w4a8 import packed_reference
        from benchmarks.run_real_w8a8_gemm import bitwise
        with torch.inference_mode():
            raw=torch.randn(72,128,device="cuda",dtype=torch.float16)
            raw[0].zero_()
            inv=(torch.rand(128,device="cuda")+.2).contiguous()
            q8,s8=quantize_weights(raw,input_scale=inv.reciprocal())
            z=torch.randn(256,128,device="cuda",dtype=torch.float16)
            z[:,64:]=z[:,:64]*.8+z[:,64:]*.2
            a,sa=quantize_activations(z,inv)
            eff=a.float()*sa[:,None]
            h=eff.T@eff/len(eff)
            p,s,diag=quantize_hessian_w4(raw,q8,s8,inv,h,row_chunk=19)
            p0,s0=old(raw,group_size=64,input_scale=inv.reciprocal())
            target=q8.float()*s8[:,None]
            def obj(px,sx):
                deq=(unpack_weights(px).float().reshape(72,2,64)*sx.T.unsqueeze(-1)).reshape(72,128)
                e=target-deq
                return ((e@h)*e).sum(-1)
            self.assertTrue(bool((obj(p,s)<=obj(p0,s0)+1e-4).all().item()))
            self.assertLess(diag["selected_loss"],diag["baseline_loss"])
            self.assertEqual(diag["baseline_rows"]+diag["diagonal_rows"]+diag["gptq_rows"],72)
            self.assertEqual(p.shape,(72,64))
            self.assertEqual(s.shape,(2,72))
            self.assertTrue(torch.equal(unpack_weights(p)[0],torch.zeros(128,device="cuda",dtype=torch.int8)))
            x=z[:32].contiguous()
            want=packed_reference(torch,x,p,s,64,inv,torch.arange(72,device="cuda"))
            got=linear(x,pack_weights(p),s,group_size=64,variant=(4,2,2),inverse_scale=inv)
            self.assertTrue(bitwise(torch,got,want))
            with self.assertRaises(ValueError):
                quantize_hessian_w4(raw,q8,s8,inv,h,row_chunk=0)


if __name__=="__main__":
    unittest.main()
