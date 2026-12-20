import unittest

from benchmarks.run_real_w4a8_native import rank
from isocline_infer.kernels.w4a8_native import VARIANTS

try:
    import torch
    import triton
except ImportError:
    torch = None


class Policy(unittest.TestCase):
    def test_exact_signed_digit_identity(self):
        for a in range(-128, 128):
            for w in range(-8, 8):
                self.assertEqual(a*w, (a & 15)*w + 16*(a >> 4)*w)

    def test_rank(self):
        def row(w8, v1, exact=True, stable=True):
            return dict(status="ok", variant=(4,2), kernel_exact=exact,
                        vs_w8=dict(speedup=w8,stable=stable), vs_v1=dict(speedup=v1,stable=stable))
        a=dict(candidates={"win":row(1.3,1.4),"slow":row(1.2,.9),
                           "wrong":row(2,2,False),"drift":row(2,2,stable=False)})
        b=dict(candidates={"win":row(1.1,1.5),"slow":row(1.3,1.3),
                           "wrong":row(2,2),"drift":row(2,2)})
        self.assertEqual([r["candidate"] for r in rank([a,b])],["win"])
        with self.assertRaises(ValueError):
            rank([a])


@unittest.skipIf(torch is None, "PyTorch/Triton unavailable")
class GPU(unittest.TestCase):
    def setUp(self):
        if not torch.cuda.is_available() or torch.cuda.get_device_capability(0)!=(8,6):
            self.skipTest("SM86 CUDA required")
        torch.manual_seed(77)
        torch.backends.cuda.matmul.allow_tf32=False

    def test_weight_layout(self):
        from isocline_infer.kernels.w4a8_native import pack_weights
        x=torch.randint(256,(24,64),device="cuda",dtype=torch.uint8)
        b=pack_weights(x)
        self.assertEqual(tuple(b.shape),(3,2,32,2))
        self.assertEqual(b.numel()*b.element_size(),x.numel())
        for n,k,l in ((0,0,0),(2,1,31),(1,0,19),(2,1,5)):
            row=n*8+l//4
            byte=k*32+(l%4)*4
            expected=torch.cat((x[row,byte:byte+4],x[row,byte+16:byte+20]))
            self.assertTrue(torch.equal(b[n,k,l].view(torch.uint8),expected))
        with self.assertRaises(ValueError):
            pack_weights(x[:23])

    def test_raw_signed_extremes(self):
        from isocline_infer.kernels.w4a8_native import pack_weights,load_extension
        a=torch.arange(-128,128,device="cuda",dtype=torch.int16).to(torch.int8).repeat(17,1)
        # Include -8 and -128; V1's quantizer normally excludes them.
        w=torch.randint(-8,8,(72,256),device="cuda",dtype=torch.int8)
        p=((w[:,::2].to(torch.int16)&15)|((w[:,1::2].to(torch.int16)&15)<<4)).to(torch.uint8)
        b=pack_weights(p)
        sa=torch.full((17,),.125,device="cuda")
        for g in (0,64,128):
            step=g or 256
            sw=torch.rand((256//step,72),device="cuda")+.01
            if not g:
                expected=((a.float()@w.float().T)*sa[:,None]*sw[0]).half()
            else:
                expected=torch.zeros((17,72),device="cuda")
                for gi in range(256//step):
                    start=gi*step
                    expected=expected+(a[:,start:start+step].float()@w[:,start:start+step].float().T)*sw[gi]
                expected=(expected*sa[:,None]).half()
            for v in VARIANTS:
                got=load_extension().gemm(a,sa,b,sw,g,*v)
                self.assertTrue(torch.equal(got.view(torch.int16),expected.view(torch.int16)),(g,v))

    def test_full_exact_and_ragged(self):
        from isocline_infer.kernels.w4a8_native import pack_weights,linear
        from isocline_infer.kernels.w4a8_triton import quantize_weights,linear as v1
        from benchmarks.run_real_w4a8 import packed_reference
        from benchmarks.run_real_w8a8_gemm import bitwise
        with torch.inference_mode():
            w=torch.randn(72,896,device="cuda",dtype=torch.float16)*.1
            inv=torch.rand(896,device="cuda")+.2
            for g in (0,64,128):
                p,s=quantize_weights(w,group_size=g,input_scale=inv.reciprocal())
                b=pack_weights(p)
                for m in (1,17,32):
                    x=torch.randn(m,896,device="cuda",dtype=torch.float16)
                    ref=packed_reference(torch,x,p,s,g,inv,torch.arange(72,device="cuda"))
                    v=v1(x,p,s,group_size=g,tile=(32,64,g or 128,4,2),inverse_scale=inv)
                    self.assertTrue(bitwise(torch,v,ref))
                    for variant in VARIANTS:
                        y=linear(x,b,s,group_size=g,variant=variant,inverse_scale=inv)
                        self.assertTrue(bitwise(torch,y,ref),(m,g,variant))

    def test_graph_updates(self):
        from isocline_infer.kernels.w4a8_native import pack_weights,linear
        from isocline_infer.kernels.w4a8_triton import quantize_weights
        from benchmarks.run_real_w4a8 import packed_reference
        from benchmarks.run_real_w8a8_gemm import bitwise
        with torch.inference_mode():
            w=torch.randn(72,896,device="cuda",dtype=torch.float16)
            x=torch.randn(32,896,device="cuda",dtype=torch.float16)
            p,s=quantize_weights(w,group_size=64)
            b=pack_weights(p)
            stream=torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                linear(x,b,s,group_size=64,variant=(4,4))
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph,stream=stream):
                y=linear(x,b,s,group_size=64,variant=(4,4))
            for _ in range(2):
                x.copy_(torch.randn_like(x))
                graph.replay()
                torch.cuda.synchronize()
                ref=packed_reference(torch,x,p,s,64,None,torch.arange(72,device="cuda"))
                self.assertTrue(bitwise(torch,y,ref))
            with self.assertRaises(ValueError):
                linear(x[:1].repeat(33,1),b,s,group_size=64)


if __name__=="__main__":
    unittest.main()
