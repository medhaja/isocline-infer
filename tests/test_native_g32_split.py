import unittest
from isocline_infer.kernels.w4a8_g32_split import variants
from benchmarks.run_real_g32_split import bounds,rank

try:
    import torch
    import triton
except ImportError:
    torch=None


class Policy(unittest.TestCase):
    def test_partition_and_dispatch(self):
        for s in (2,4,8,16):
            b=bounds(152,s)
            self.assertEqual([g for a,z in b for g in range(a,z)],list(range(152)))
            self.assertTrue(all(z>a for a,z in b))
        self.assertEqual(len(variants(1)),24)
        self.assertEqual(len(variants(4)),12)
        self.assertEqual(len(variants(32)),24)
        self.assertTrue(all(v[-1]<=4 for v in variants(17,128)))
        with self.assertRaises(ValueError):
            variants(33)

    def test_gate(self):
        def row(fp16=1.2,seq=2.,exact=True,ret=True,stable=True):
            return dict(status="ok",variant=("mma",4,1,4),exact_partition_oracle=[exact,exact],
                        reassociation_passed=ret,vs_fp16=dict(speedup=fp16,stable=stable),
                        vs_seq=dict(speedup=seq,stable=True))
        a=dict(candidates=dict(win=row(),bad=row(exact=False),unstable=row(stable=False),
                               changed=row(ret=False),slow=row(fp16=.9),slowseq=row(seq=.99)))
        self.assertEqual([r["candidate"] for r in rank([a,a])],["win"])


@unittest.skipIf(torch is None,"PyTorch/Triton unavailable")
class GPU(unittest.TestCase):
    def setUp(self):
        if not torch.cuda.is_available() or torch.cuda.get_device_capability(0)!=(8,6):
            self.skipTest("SM86 required")
        torch.manual_seed(891)
        torch.backends.cuda.matmul.allow_tf32=False

    def test_long_k_exact_partition(self):
        from isocline_infer.kernels.w4a8_g32_split import pack_weights,linear
        from isocline_infer.kernels.w4a8_g32_native import linear as seq
        from isocline_infer.kernels.w4a8_triton import quantize_weights
        from benchmarks.run_real_g32_split import group_products,split_oracle,reassociation
        from benchmarks.run_real_w8a8_gemm import bitwise
        with torch.inference_mode():
            w=torch.randn(72,4864,device="cuda",dtype=torch.float16)
            inv=torch.rand(4864,device="cuda")+.2
            p,s=quantize_weights(w,group_size=32,input_scale=inv.reciprocal())
            b=pack_weights(p,s)
            for m in (1,4,17,32):
                x=torch.randn(m,4864,device="cuda",dtype=torch.float16)
                products,sa=group_products(torch,x,p,s,inv)
                want={z:split_oracle(torch,products,sa,z) for z in (2,4,8,16)}
                ref=seq(x,b,variant=("mma",4,1,1),inverse_scale=inv)
                for v in variants(m):
                    y=linear(x,b,variant=v,inverse_scale=inv)
                    self.assertTrue(bitwise(torch,y,want[v[-1]]),(m,v))
                    self.assertTrue(reassociation(torch,ref,y)["passed"],(m,v))
                del products

    def test_graph_replay(self):
        from isocline_infer.kernels.w4a8_g32_split import pack_weights,linear
        from isocline_infer.kernels.w4a8_triton import quantize_weights
        from benchmarks.run_real_g32_split import group_products,split_oracle
        from benchmarks.run_real_w8a8_gemm import bitwise
        with torch.inference_mode():
            x=torch.randn(32,4864,device="cuda",dtype=torch.float16)
            w=torch.randn(72,4864,device="cuda",dtype=torch.float16)
            p,s=quantize_weights(w,group_size=32)
            b=pack_weights(p,s)
            v=("mma",4,2,8)
            stream=torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                linear(x,b,variant=v)
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph,stream=stream):
                y=linear(x,b,variant=v)
            x.copy_(torch.randn_like(x))
            graph.replay()
            torch.cuda.synchronize()
            products,sa=group_products(torch,x,p,s,None)
            self.assertTrue(bitwise(torch,y,split_oracle(torch,products,sa,8)))


if __name__=="__main__":
    unittest.main()
