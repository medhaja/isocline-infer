import unittest
from benchmarks.run_w8a8_preflight import shapes,tiles,kernel_has_int8_mma
from types import SimpleNamespace

try:
    import torch
    import triton
except ImportError:
    torch=None


class W8A8Policy(unittest.TestCase):
    def test_shapes(self):
        self.assertEqual(shapes(dict(hidden=896,kv=128,intermediate=4864,vocab=151936))[-1],
                         ("lm_head",896,151936,False))
    def test_tiles(self):
        for m in (1,8,32,128,512,1024,4096):
            for bm,bn,bk,warps,stages in tiles(m):
                self.assertEqual(bm%16,0)
                self.assertEqual(bn%32,0)
                self.assertEqual(bk%32,0)
    def test_ptx_detection(self):
        h=SimpleNamespace(asm={"ptx":"mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32;\n"})
        self.assertTrue(kernel_has_int8_mma(h)[0])
        self.assertFalse(kernel_has_int8_mma(SimpleNamespace(asm={"ptx":"fma.rn.f32"}))[0])


@unittest.skipIf(torch is None,"PyTorch/Triton absent")
class W8A8Kernel(unittest.TestCase):
    def test_gpu_math_and_graph(self):
        if not torch.cuda.is_available(): self.skipTest("CUDA absent")
        from isocline_infer.kernels.w8a8_triton import linear,quantize_weights,quantize_activations
        torch.manual_seed(5)
        torch.backends.cuda.matmul.allow_tf32=False
        with torch.inference_mode():
            # Irregular M,N,K exercise every mask; include zero and nonzero rows.
            for m,k,n in ((1,37,93),(17,128,127),(33,896,128)):
                with self.subTest(m=m,k=k,n=n):
                    x=torch.randn(m,k,device="cuda",dtype=torch.float16)
                    x[0].zero_()
                    w=torch.randn(n,k,device="cuda",dtype=torch.float16)*0.02
                    w[0].zero_()
                    b=torch.randn(n,device="cuda",dtype=torch.float16)
                    q,s=quantize_weights(w,chunk_rows=31)
                    a,sa=quantize_activations(x)
                    ref_a=(x.float()/sa[:,None]).round().clamp(-127,127).to(torch.int8)
                    self.assertTrue(torch.equal(a,ref_a))
                    # Disable TF32: FP32 integer dot is exact for these small input ranges.
                    ref=(a.float() @ q.float().T)*sa[:,None]*s[None,:]+b.float()
                    got,h=linear(x,q,s,b,tile=tiles(m)[0],return_kernel=True)
                    self.assertTrue(kernel_has_int8_mma(h)[0])
                    torch.testing.assert_close(got,ref.half(),atol=0.002,rtol=0.001)
                    if m==17:
                        stream=torch.cuda.Stream()
                        stream.wait_stream(torch.cuda.current_stream())
                        with torch.cuda.stream(stream):
                            linear(x,q,s,b,tile=tiles(m)[0])
                        torch.cuda.current_stream().wait_stream(stream)
                        graph=torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph,stream=stream):
                            value=linear(x,q,s,b,tile=tiles(m)[0])
                        graph.replay()
                        torch.cuda.synchronize()
                        torch.testing.assert_close(got,value,atol=0,rtol=0)
