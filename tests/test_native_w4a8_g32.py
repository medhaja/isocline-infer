import unittest
from isocline_infer.kernels.w4a8_g32_native import variants
from benchmarks.run_real_w4a8_g32 import rank

try:
    import torch
    import triton
except ImportError:
    torch=None


class Policy(unittest.TestCase):
    def test_variants_and_rank(self):
        self.assertEqual(len(variants(1)),10)
        self.assertEqual(len(variants(16)),5)
        self.assertEqual(len(variants(32)),10)
        self.assertTrue(all(v[0]=="mma" for v in variants(32)))
        with self.assertRaises(ValueError): variants(33)
        def r(s,exact=True,stable=True):
            return dict(status="ok",kernel_exact=exact,variant=("mma",4,1,1),
                        vs_w8=dict(speedup=s,stable=stable),vs_ref=dict(speedup=2,stable=True))
        a=dict(candidates={"win":r(1.2),"bad":r(2,False),"unstable":r(2,stable=False)})
        b=dict(candidates={"win":r(1.1),"bad":r(2),"unstable":r(2)})
        self.assertEqual([v["candidate"] for v in rank([a,b])],["win"])


@unittest.skipIf(torch is None,"PyTorch/Triton unavailable")
class GPU(unittest.TestCase):
    def setUp(self):
        if not torch.cuda.is_available() or torch.cuda.get_device_capability(0)!=(8,6):
            self.skipTest("SM86 required")
        torch.manual_seed(619)
        torch.backends.cuda.matmul.allow_tf32=False

    def test_combined_weight_layout(self):
        from isocline_infer.kernels.w4a8_g32_native import pack_weights
        p=torch.randint(256,(24,32),device="cuda",dtype=torch.uint8)
        s=torch.rand(2,24,device="cuda")
        out=pack_weights(p,s)
        self.assertEqual(out.shape,(3,2,40))
        self.assertEqual(out.numel()*out.element_size(),p.numel()+s.numel()*4)
        for nt,kt,lane in ((0,0,0),(2,1,31),(1,1,19)):
            buf=out[nt,kt,:32].view(torch.uint8)
            r=nt*8+lane//4
            c=kt*16+(lane%4)*2
            self.assertTrue(torch.equal(buf[lane*4:lane*4+2],p[r,c:c+2]))
            self.assertTrue(torch.equal(buf[lane*4+2:lane*4+4],p[r,c+8:c+10]))
            self.assertTrue(torch.equal(out[nt,kt,32:].view(torch.float32),s[kt,nt*8:nt*8+8]))

    def test_exact_raw_signed_extremes(self):
        from isocline_infer.kernels.w4a8_g32_native import pack_weights,load_extension
        w=torch.randint(-8,8,(72,256),device="cuda",dtype=torch.int8)
        p=((w[:,::2].to(torch.int16)&15)|((w[:,1::2].to(torch.int16)&15)<<4)).to(torch.uint8)
        s=torch.rand((8,72),device="cuda")+.02
        b=pack_weights(p,s)
        a=torch.randint(-128,128,(32,256),device="cuda",dtype=torch.int8)
        a[0]=torch.arange(-128,128,device="cuda",dtype=torch.int16).to(torch.int8)
        sa=torch.rand(32,device="cuda")*.125+.001
        for m in (1,17,32):
            x=a[:m]
            ref=torch.zeros((m,72),device="cuda")
            for gi in range(8):
                lo=gi*32
                ref=ref+(x[:,lo:lo+32].float()@w[:,lo:lo+32].float().T)*s[gi]
            ref=(ref*sa[:m,None]).half()
            for e,warps,n,mt in variants(m):
                out=load_extension().gemm(x,sa[:m],b,warps,n,mt,e=="vector")
                self.assertTrue(torch.equal(out.view(torch.int16),ref.view(torch.int16)),(m,e,warps,n,mt))

    def test_full_reference_and_graph(self):
        from isocline_infer.kernels.w4a8_g32_native import pack_weights,linear
        from isocline_infer.kernels.w4a8_triton import quantize_weights,linear as reflinear
        from benchmarks.run_real_w4a8 import packed_reference
        from benchmarks.run_real_w8a8_gemm import bitwise
        with torch.inference_mode():
            w=torch.randn(72,896,device="cuda",dtype=torch.float16)
            inv=torch.rand(896,device="cuda")+.2
            p,s=quantize_weights(w,group_size=32,input_scale=inv.reciprocal())
            b=pack_weights(p,s)
            for m,variant in ((1,("vector",4,2,1)),(32,("mma",4,2,2))):
                x=torch.randn(m,896,device="cuda",dtype=torch.float16)
                def fn(): return linear(x,b,variant=variant,inverse_scale=inv)
                stream=torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    fn()
                torch.cuda.current_stream().wait_stream(stream)
                torch.cuda.synchronize()
                graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph,stream=stream):
                    y=fn()
                for _ in range(2):
                    x.copy_(torch.randn_like(x))
                    graph.replay()
                    torch.cuda.synchronize()
                    ref=packed_reference(torch,x,p,s,32,inv,torch.arange(72,device="cuda"))
                    v1=reflinear(x,p,s,group_size=32,tile=(32,64,32,4,2),inverse_scale=inv)
                    self.assertTrue(bitwise(torch,ref,v1))
                    self.assertTrue(bitwise(torch,y,ref))
                del graph,y
            with self.assertRaises(ValueError):
                linear(x,b,variant=("vector",4,1,1))


if __name__=="__main__":
    unittest.main()
