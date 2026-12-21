import unittest
from isocline_infer.kernels.w8a8_native_split import variants
from benchmarks.run_real_native_w8a8 import rank,reference_tiles,oracle

try:
    import torch
    import triton
except ImportError:
    torch=None


class Policy(unittest.TestCase):
    def test_variants(self):
        self.assertEqual(len(variants(1)),30)
        self.assertEqual(len(variants(4)),15)
        self.assertEqual(len(variants(32)),30)
        self.assertTrue(all(v[-1]<=2 for v in variants(1,32)))
        self.assertRaises(ValueError,variants,33)
        self.assertRaises(ValueError,variants,1,17)

    def test_reference_tiles(self):
        self.assertEqual(reference_tiles("gate_up",32,896,9728),((32,64,128,4,2),))
        self.assertEqual(len(reference_tiles("down",32,4864,896)),2)

    def test_rank_requires_two_exact_and_stable_sweeps(self):
        def row(speed=1.2,exact=True,stable=True):
            return dict(status="ok",variant=("mma",4,1,8),exact_panels=[exact,exact],
                exact_oracle=[True,True],comparisons={c:dict(speedup=speed,stable=stable)
                    for c in ("fp16","w8","w8_extra")})
        a={"candidates":dict(win=row(),slow=row(.9),wrong=row(exact=False),unstable=row(stable=False))}
        self.assertEqual([r["candidate"] for r in rank([a,a],"fp16")],["win"])
        b={"candidates":dict(a["candidates"])}
        b["candidates"]["win"]=row(.99)
        self.assertEqual(rank([a,b],"fp16"),[])


@unittest.skipIf(torch is None,"PyTorch/Triton unavailable")
class GPU(unittest.TestCase):
    def setUp(self):
        if not torch.cuda.is_available() or torch.cuda.get_device_capability(0)!=(8,6):
            self.skipTest("SM86 required")
        torch.manual_seed(381)
        torch.backends.cuda.matmul.allow_tf32=False

    @staticmethod
    def independent_a(q):
        m,k=q.shape
        mt=(m+15)//16
        padded=torch.zeros((mt*16,k),device=q.device,dtype=torch.int8)
        padded[:m]=q
        return padded.reshape(mt,2,8,k//16,4,4).permute(0,3,2,4,1,5).contiguous().reshape(mt,k//16,32,8).view(torch.int32)

    def test_fragment_quantization_exact(self):
        from isocline_infer.kernels.w8a8_fragment_quant import quantize_fragments
        from isocline_infer.kernels.w8a8_triton import quantize_activations
        with torch.inference_mode():
            for m,k in ((1,896),(4,4864),(17,896),(32,4864)):
                x=torch.randn(m,k,device="cuda",dtype=torch.float16)
                x[0].zero_()
                for inv in (None,torch.rand(k,device="cuda")+.2):
                    q,s=quantize_activations(x,inv)
                    packed,sp=quantize_fragments(x,inv)
                    self.assertTrue(torch.equal(s.view(torch.int32),sp.view(torch.int32)))
                    self.assertTrue(torch.equal(self.independent_a(q),packed),(m,k))

    def test_extreme_signed_integer_dot(self):
        from isocline_infer.kernels.w8a8_native_split import pack_weights,load_extension
        from benchmarks.run_real_w8a8_gemm import bitwise
        with torch.inference_mode():
            k,n=4864,72
            w=torch.randint(-128,128,(n,k),device="cuda",dtype=torch.int8)
            w[0].fill_(-128)
            w[1].fill_(127)
            wp=pack_weights(w)
            sw=torch.ones(n,device="cuda")*.00013
            ext=load_extension()
            for m in (1,4,17,32):
                a=torch.randint(-128,128,(m,k),device="cuda",dtype=torch.int8)
                a[0].fill_(-128)
                sa=torch.ones(m,device="cuda")*.00021
                ap=self.independent_a(a)
                expected=oracle(torch,a,sa,w,sw)
                for e,warps,mt,s in variants(m,k):
                    got=ext.gemm(a if e=="vector" else ap,sa,wp,sw,m,k,warps,mt,s,e=="vector")
                    self.assertTrue(bitwise(torch,got,expected),(m,e,warps,mt,s))

    def test_linear_and_graph_replay(self):
        from isocline_infer.kernels.w8a8_native_split import pack_weights,linear
        from isocline_infer.kernels.w8a8_triton import linear as reference,quantize_weights
        from benchmarks.run_real_w8a8_gemm import bitwise
        with torch.inference_mode():
            x=torch.randn(32,4864,device="cuda",dtype=torch.float16)
            w=torch.randn(72,4864,device="cuda",dtype=torch.float16)*.1
            inv=torch.rand(4864,device="cuda")+.2
            qw,sw=quantize_weights(w,input_scale=inv.reciprocal())
            wp=pack_weights(qw)
            variant=("mma",4,2,8)
            stream=torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                linear(x,wp,sw,variant=variant,inverse_scale=inv)
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph,stream=stream):
                y=linear(x,wp,sw,variant=variant,inverse_scale=inv)
            x.copy_(torch.randn_like(x))
            graph.replay()
            torch.cuda.synchronize()
            ref=reference(x,qw,sw,tile=(32,64,128,4,2),inverse_scale=inv)
            self.assertTrue(bitwise(torch,y,ref))


if __name__=="__main__":
    unittest.main()
