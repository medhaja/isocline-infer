import unittest
from benchmarks.run_real_g32_mlp import active_control,rank
from benchmarks.run_real_w4a8 import parse_cases
from benchmarks.run_real_g32_mlp import CASES

try:
    import torch
    import triton
except ImportError:
    torch=None


class Policy(unittest.TestCase):
    def test_controls(self):
        for m in (1,4,16,32):
            self.assertEqual(active_control("down",m),"fp16")
            self.assertEqual(active_control("gate_up",m),"w8" if m>=16 else "fp16")
        self.assertEqual(len(parse_cases(CASES,set(CASES))),8)
        with self.assertRaises(ValueError):
            active_control("down",128)

    def test_rank_requires_fp16_and_w8_for_active_w8(self):
        def row(w8=1.2,fp16=1.3,exact=True,stable=True):
            return dict(status="ok",variant=("mma",4,1,1),kernel_exact=exact,
                        exact_full_panels=[True,True],exact_oracle_panels=[True,True],
                        vs_fp16=dict(speedup=fp16,stable=stable),
                        vs_w8=dict(speedup=w8,stable=True),vs_ref=dict(speedup=2.,stable=True))
        a=dict(candidates=dict(win=row(),fails_fp16=row(fp16=.98),fails_w8=row(w8=1.01),
                               bad=row(exact=False),unstable=row(stable=False)))
        b=dict(candidates=dict(a["candidates"]))
        self.assertEqual([r["candidate"] for r in rank([a,b],"w8")],["win"])
        self.assertEqual({r["candidate"] for r in rank([a,b],"fp16")},{"win","fails_w8"})


@unittest.skipIf(torch is None,"PyTorch/Triton unavailable")
class GPU(unittest.TestCase):
    def test_long_k_native_math(self):
        if not torch.cuda.is_available() or torch.cuda.get_device_capability(0)!=(8,6):
            self.skipTest("SM86 required")
        from isocline_infer.kernels.w4a8_g32_native import pack_weights,linear
        from isocline_infer.kernels.w4a8_triton import quantize_weights
        from benchmarks.run_real_w4a8 import packed_reference
        from benchmarks.run_real_w8a8_gemm import bitwise
        torch.manual_seed(19)
        torch.backends.cuda.matmul.allow_tf32=False
        with torch.inference_mode():
            w=torch.randn(72,4864,device="cuda",dtype=torch.float16)
            inv=torch.rand(4864,device="cuda")+.2
            p,s=quantize_weights(w,group_size=32,input_scale=inv.reciprocal())
            b=pack_weights(p,s)
            idx=torch.arange(72,device="cuda")
            for m,v in ((1,("vector",4,1,1)),(4,("mma",4,1,1)),(32,("mma",8,1,2))):
                x=torch.randn(m,4864,device="cuda",dtype=torch.float16)
                y=linear(x,b,variant=v,inverse_scale=inv)
                self.assertTrue(bitwise(torch,y,packed_reference(torch,x,p,s,32,inv,idx)),m)


if __name__=="__main__":
    unittest.main()
