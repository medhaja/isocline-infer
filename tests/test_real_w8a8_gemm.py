import unittest
from benchmarks.run_real_w8a8_gemm import parse_cases,tiles,rank,DEFAULT_CASES
from isocline_infer.models.w8a8_policy import select_tile

try:
    import torch
    import triton
except ImportError:
    torch=None


class TuningPolicyTests(unittest.TestCase):
    def test_cases(self):
        self.assertEqual(len(parse_cases(DEFAULT_CASES)),11)
        for bad in ([],["head:64"],["down:32"],["gate_up:16","gate_up:16"]):
            with self.assertRaises(ValueError): parse_cases(bad)

    def test_tiles(self):
        for kind,m in parse_cases(DEFAULT_CASES):
            ts=tiles(kind,m)
            self.assertEqual(ts[0],select_tile(kind,m))
            self.assertEqual(len(ts),len(set(ts)))
            for bm,bn,bk,w,s in ts:
                self.assertIn(bm,(16,32,64))
                self.assertIn(bn,(32,64,128))
                self.assertIn(bk,(32,64,128))
                self.assertIn(w,(4,8))
                self.assertIn(s,(2,3))

    def test_rank_requires_two_exact_stable_wins(self):
        def row(speed,exact=True,stable=True,status="ok"):
            return dict(status=status,bitwise_exact=exact,
                        comparison=dict(speedup=speed,stable=stable))
        a=dict(candidates={"winner":row(1.2),"fast_wrong":row(2,False),
                           "unstable":row(1.4,stable=False),"marginal":row(1.03),
                           "unsupported":row(2,status="unavailable")})
        b=dict(candidates={"winner":row(1.1),"fast_wrong":row(2),
                           "unstable":row(1.4),"marginal":row(1.2),
                           "unsupported":row(2)})
        self.assertEqual([r["candidate"] for r in rank([a,b])],["winner"])
        self.assertAlmostEqual(rank([a,b])[0]["min_speedup"],1.1)
        with self.assertRaises(ValueError): rank([a])
        with self.assertRaises(ValueError): rank([a,dict(candidates={})])


@unittest.skipIf(torch is None,"PyTorch/Triton unavailable")
class GemmGPU(unittest.TestCase):
    def setup(self):
        if not torch.cuda.is_available() or torch.cuda.get_device_capability(0)!=(8,6):
            self.skipTest("SM86 CUDA required")
        torch.manual_seed(913)
        x=torch.randn(32,896,device="cuda",dtype=torch.float16)
        w=torch.randint(-127,128,(1024,896),device="cuda",dtype=torch.int8)
        scales=torch.rand(1024,device="cuda",dtype=torch.float32)*.01+.001
        inv=torch.rand(896,device="cuda",dtype=torch.float32)+.2
        return x,w,scales,inv

    def test_expanded_tiles_exact(self):
        from isocline_infer.kernels.w8a8_triton import linear
        from benchmarks.run_real_w8a8_gemm import bitwise
        x,w,s,inv=self.setup()
        with torch.inference_mode():
            ref=linear(x,w,s,tile=(32,64,64,4,3),inverse_scale=inv)
            for tile in ((32,128,64,4,3),(32,64,128,4,2)):
                got=linear(x,w,s,tile=tile,inverse_scale=inv)
                self.assertTrue(bitwise(torch,ref,got))

    def test_intmm_exact_and_graph_updates(self):
        from isocline_infer.kernels.w8a8_triton import linear
        from isocline_infer.kernels.w8a8_intmm import intmm
        from benchmarks.run_real_w8a8_gemm import bitwise
        x,w,s,inv=self.setup()
        with torch.inference_mode():
            ref=linear(x,w,s,tile=(32,64,64,4,3),inverse_scale=inv)
            try:
                got=intmm(x,w,s,inverse_scale=inv)
                torch.cuda.synchronize()
            except RuntimeError as exc:
                torch.cuda.synchronize()
                self.skipTest(f"Optional int_mm unavailable: {exc}")
            self.assertTrue(bitwise(torch,ref,got))
            stream=torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                intmm(x,w,s,inverse_scale=inv)
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()
            g=torch.cuda.CUDAGraph()
            with torch.cuda.graph(g,stream=stream):
                got=intmm(x,w,s,inverse_scale=inv)
            x.copy_(torch.randn_like(x))
            g.replay()
            torch.cuda.synchronize()
            ref=linear(x,w,s,tile=(32,64,64,4,3),inverse_scale=inv)
            self.assertTrue(bitwise(torch,ref,got))
            with self.assertRaises(ValueError):
                intmm(x[:16],w,s,inverse_scale=inv)


if __name__=="__main__":
    unittest.main()
