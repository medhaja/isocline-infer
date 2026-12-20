import unittest

from benchmarks.run_real_w4a8_native import rank
from isocline_infer.kernels.w4a8_native import REUSE_VARIANTS

try:
    import torch
    import triton
except ImportError:
    torch = None


class Policy(unittest.TestCase):
    def test_rank_requires_faster_than_v2(self):
        def row(v2, stable=True, exact=True):
            return dict(status="ok",variant=(4,2,2),kernel_exact=exact,
                        vs_w8=dict(stable=True,speedup=1.3),
                        vs_v1=dict(stable=True,speedup=2.0),
                        vs_v2=dict(stable=stable,speedup=v2))
        a=dict(candidates={"win":row(1.2),"slow":row(1.04),
                           "drift":row(1.4,False),"bad_math":row(2,exact=False)})
        b=dict(candidates={"win":row(1.1),"slow":row(1.2),
                           "drift":row(1.4),"bad_math":row(2)})
        self.assertEqual([r["candidate"] for r in rank([a,b],require_v2=True)],["win"])
        self.assertEqual(rank([a,b],require_v2=True)[0]["min_v2_speedup"],1.1)
        del b["candidates"]["win"]["vs_v2"]
        self.assertEqual(rank([a,b],require_v2=True),[])


@unittest.skipIf(torch is None,"PyTorch/Triton unavailable")
class GPU(unittest.TestCase):
    def setUp(self):
        if not torch.cuda.is_available() or torch.cuda.get_device_capability(0)!=(8,6):
            self.skipTest("SM86 CUDA required")
        torch.manual_seed(531)
        torch.backends.cuda.matmul.allow_tf32=False

    def test_two_m_tiles_integer_dots(self):
        from isocline_infer.kernels.w4a8_native import pack_weights,load_extension
        # Different rows in both tiles, all signed byte/nibble values, ragged N tile groups.
        k,n=256,72
        a=torch.randint(-128,128,(32,k),device="cuda",dtype=torch.int8)
        a[0]=torch.arange(-128,128,device="cuda",dtype=torch.int16).to(torch.int8)
        a[31]=-a[0]
        w=torch.randint(-8,8,(n,k),device="cuda",dtype=torch.int8)
        p=((w[:,::2].to(torch.int16)&15)|((w[:,1::2].to(torch.int16)&15)<<4)).to(torch.uint8)
        b=pack_weights(p)
        for m in (17,23,32):
            x=a[:m]
            sa=torch.rand(m,device="cuda")*.125+.002
            for g in (0,64,128):
                step=g or k
                sw=torch.rand((k//step,n),device="cuda")+.01
                if g==0:
                    ref=((x.float()@w.float().T)*sa[:,None]*sw[0]).half()
                else:
                    ref=torch.zeros((m,n),device="cuda")
                    for gi in range(k//step):
                        lo=gi*step
                        ref=ref+(x[:,lo:lo+step].float()@w[:,lo:lo+step].float().T)*sw[gi]
                    ref=(ref*sa[:,None]).half()
                for variant in REUSE_VARIANTS:
                    y=load_extension().gemm(x,sa,b,sw,g,*variant)
                    self.assertTrue(torch.equal(y.view(torch.int16),ref.view(torch.int16)),(m,g,variant))

    def test_full_v2_parity_and_validation(self):
        from isocline_infer.kernels.w4a8_native import pack_weights,linear,load_extension
        from isocline_infer.kernels.w4a8_triton import quantize_weights
        from benchmarks.run_real_w4a8 import packed_reference
        from benchmarks.run_real_w8a8_gemm import bitwise
        with torch.inference_mode():
            w=torch.randn(72,896,device="cuda",dtype=torch.float16)*.2
            x=torch.randn(32,896,device="cuda",dtype=torch.float16)
            inv=torch.rand(896,device="cuda")+.2
            for g in (0,64,128):
                p,s=quantize_weights(w,group_size=g,input_scale=inv.reciprocal())
                b=pack_weights(p)
                ref=packed_reference(torch,x,p,s,g,inv,torch.arange(72,device="cuda"))
                old=linear(x,b,s,group_size=g,variant=(4,1),inverse_scale=inv)
                self.assertTrue(bitwise(torch,old,ref))
                for v in REUSE_VARIANTS:
                    out=linear(x,b,s,group_size=g,variant=v,inverse_scale=inv)
                    self.assertTrue(bitwise(torch,out,ref),(g,v))
                with self.assertRaises(ValueError):
                    linear(x[:16],b,s,group_size=g,variant=(4,1,2))
            a=torch.zeros((16,896),device="cuda",dtype=torch.int8)
            sa=torch.ones(16,device="cuda")
            with self.assertRaises(RuntimeError):
                load_extension().gemm(a,sa,b,s,128,4,1,2)

    def test_graph_updates_both_row_tiles(self):
        from isocline_infer.kernels.w4a8_native import pack_weights,linear
        from isocline_infer.kernels.w4a8_triton import quantize_weights
        from benchmarks.run_real_w4a8 import packed_reference
        from benchmarks.run_real_w8a8_gemm import bitwise
        with torch.inference_mode():
            x=torch.randn(32,896,device="cuda",dtype=torch.float16)
            p,s=quantize_weights(torch.randn(72,896,device="cuda",dtype=torch.float16),group_size=64)
            b=pack_weights(p)
            stream=torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                linear(x,b,s,group_size=64,variant=(4,2,2))
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph,stream=stream):
                y=linear(x,b,s,group_size=64,variant=(4,2,2))
            for start,end in ((0,16),(16,32),(0,32)):
                x[start:end].copy_(torch.randn_like(x[start:end]))
                graph.replay()
                torch.cuda.synchronize()
                ref=packed_reference(torch,x,p,s,64,None,torch.arange(72,device="cuda"))
                self.assertTrue(bitwise(torch,y,ref))


if __name__=="__main__":
    unittest.main()
