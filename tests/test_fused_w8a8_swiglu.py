import unittest
from benchmarks.run_fused_w8a8_swiglu import tiles

try:
    import torch
    import triton
except ImportError:
    torch=None


class TileTests(unittest.TestCase):
    def test_tiles(self):
        for m in (8,16,32,64,128,256,512,1024,2048,4096):
            self.assertTrue(tiles(m))
            for bm,bn,bk,warps,stages in tiles(m):
                self.assertEqual(bm%16,0)
                self.assertEqual(bn%32,0)
                self.assertEqual(bk,64)


@unittest.skipIf(torch is None,"PyTorch/Triton unavailable")
class FusedMath(unittest.TestCase):
    def test_gpu_math_graph(self):
        if not torch.cuda.is_available(): self.skipTest("CUDA unavailable")
        from isocline_infer.kernels.w8a8_triton import linear,quantize_weights,packed_swiglu
        from isocline_infer.kernels.w8a8_fused_swiglu import fused_gate_up
        from benchmarks.run_w8a8_preflight import kernel_has_int8_mma
        torch.manual_seed(37)
        with torch.inference_mode():
            for m,k,i in ((9,37,97),(32,896,4864),(129,896,128)):
                x=torch.randn(m,k,device="cuda",dtype=torch.float16)
                w=torch.randn(2*i,k,device="cuda",dtype=torch.float16)*.02
                for smooth in (False,True):
                    s=torch.linspace(.5,2,k,device="cuda") if smooth else None
                    inv=None if s is None else s.reciprocal().contiguous()
                    q,ws=quantize_weights(w,input_scale=s)
                    base=packed_swiglu(linear(x,q,ws,inverse_scale=inv,tile=(32,64,64,4,3)))
                    for tile in tiles(m):
                        y,h=fused_gate_up(x,q,ws,inverse_scale=inv,tile=tile,return_kernel=True)
                        self.assertTrue(kernel_has_int8_mma(h)[0])
                        torch.testing.assert_close(y,base,rtol=.001,atol=.001)
                    if m==32:
                        stream=torch.cuda.Stream()
                        stream.wait_stream(torch.cuda.current_stream())
                        with torch.cuda.stream(stream):
                            fused_gate_up(x,q,ws,inverse_scale=inv,tile=tiles(m)[0])
                        torch.cuda.current_stream().wait_stream(stream)
                        g=torch.cuda.CUDAGraph()
                        with torch.cuda.graph(g,stream=stream):
                            captured=fused_gate_up(x,q,ws,inverse_scale=inv,tile=tiles(m)[0])
                        g.replay()
                        torch.cuda.synchronize()
                        torch.testing.assert_close(captured,base,rtol=.001,atol=.001)
