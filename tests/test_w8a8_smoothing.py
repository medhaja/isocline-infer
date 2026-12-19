import unittest

from benchmarks.run_linux_w8a8_ablation import active, numerical_gate,overrides
try:
    import torch
except ImportError:
    torch=None


class SmoothPolicy(unittest.TestCase):
    def test_profiles(self):
        self.assertEqual(overrides("smooth_combined")["ISOCLINE_INFER_W8A8_MODE"],"smooth_combined")
        self.assertEqual(overrides("smooth_mlp")["ISOCLINE_INFER_BATCH_PREFILL"],"off")
        self.assertTrue(active("smooth_combined",{"head_calls":1,"gate_up_calls":1,"down_calls":1}))
    def test_quality_gate_unchanged(self):
        report=dict(max_relative_rmse=.02,min_cosine=.999,top1_mismatches=2,checkpoints=100)
        counts={"head_calls":1,"gate_up_calls":1,"down_calls":1}
        self.assertTrue(numerical_gate(report,"smooth_combined",counts,{"test":{"delta_nll":.09}}))
        self.assertFalse(numerical_gate(report,"smooth_combined",counts,{"test":{"delta_nll":.11}}))


@unittest.skipIf(torch is None,"PyTorch unavailable")
class SmoothMath(unittest.TestCase):
    def test_factorization_cpu(self):
        from isocline_infer.models.w8a8_smoothing import smooth_scale
        torch.manual_seed(5)
        x=torch.randn(16,128)
        w=torch.randn(64,128)
        x[:,3]*=20
        s=smooth_scale(x.abs().amax(0),w.abs().amax(0))
        self.assertTrue(bool((s>=1/16).all() and (s<=16).all()))
        torch.testing.assert_close((x/s)@(w*s).T,x@w.T,atol=1e-4,rtol=1e-5)
    def test_smoothed_gpu(self):
        if not torch.cuda.is_available(): self.skipTest("CUDA unavailable")
        from isocline_infer.models.w8a8_smoothing import smooth_scale
        from isocline_infer.kernels.w8a8_triton import quantize_weights,quantize_activations,linear
        from benchmarks.run_w8a8_preflight import kernel_has_int8_mma
        torch.manual_seed(17)
        torch.backends.cuda.matmul.allow_tf32=False
        with torch.inference_mode():
            x=torch.randn(32,896,device="cuda",dtype=torch.float16)
            x[:,3]*=30
            w=torch.randn(128,896,device="cuda",dtype=torch.float16)*.02
            s=smooth_scale(x.float().abs().amax(0),w.float().abs().amax(0))
            q,ws=quantize_weights(w,input_scale=s)
            inv=s.reciprocal().contiguous()
            a,sa=quantize_activations(x,inv)
            ref=(a.float()@q.float().T)*sa[:,None]*ws[None,:]
            got,h=linear(x,q,ws,inverse_scale=inv,return_kernel=True)
            self.assertTrue(kernel_has_int8_mma(h)[0])
            torch.testing.assert_close(got,ref.half(),atol=.002,rtol=.001)
            stream=torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream): linear(x,q,ws,inverse_scale=inv)
            torch.cuda.current_stream().wait_stream(stream)
            g=torch.cuda.CUDAGraph()
            with torch.cuda.graph(g,stream=stream):
                replay=linear(x,q,ws,inverse_scale=inv)
            g.replay()
            torch.cuda.synchronize()
            torch.testing.assert_close(got,replay,atol=0,rtol=0)
