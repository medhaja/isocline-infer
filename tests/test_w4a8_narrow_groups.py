import unittest
from benchmarks.run_linux_native_w4a8_model import qualification_scope

try:
    import torch
    import triton
except ImportError:
    torch=None


class Policy(unittest.TestCase):
    def test_reference_cannot_qualify_native_serving(self):
        for g in (16,32):
            modes,ready,backend=qualification_scope(g,True)
            self.assertEqual(modes,("head",))
            self.assertEqual(ready,{"head":False})
            self.assertEqual(backend,"triton_reference")
        self.assertEqual(qualification_scope(64,True)[1],
                         {"head":True,"gate":True,"head_gate":True})
        with self.assertRaises(ValueError):
            qualification_scope(8,True)


@unittest.skipIf(torch is None,"PyTorch/Triton unavailable")
class GPU(unittest.TestCase):
    def setUp(self):
        if not torch.cuda.is_available() or torch.cuda.get_device_capability(0)!=(8,6):
            self.skipTest("SM86 required")
        torch.manual_seed(974)
        torch.backends.cuda.matmul.allow_tf32=False

    def test_narrow_groups_exact_and_tail_mask(self):
        from isocline_infer.kernels.w4a8_triton import quantize_weights,unpack_weights,linear
        from benchmarks.run_real_w4a8 import packed_reference
        from benchmarks.run_real_w8a8_gemm import bitwise
        with torch.inference_mode():
            # Ragged N ensures masked columns; strongly nonuniform groups
            # ensure G16 does not accidentally include the next 16 inputs.
            w=torch.randn(73,896,device="cuda",dtype=torch.float16)
            w[:,16::32]*=12
            w[0,:16]=0
            inv=torch.rand(896,device="cuda")+.2
            idx=torch.arange(73,device="cuda")
            for g in (16,32):
                p,s=quantize_weights(w,group_size=g,input_scale=inv.reciprocal(),chunk_rows=19)
                ws=(w.float()*inv.reciprocal()).reshape(73,896//g,g)
                peak=ws.abs().amax(-1)
                expected_s=torch.where(peak==0,torch.ones_like(peak),peak/7)
                expected_q=torch.round(ws/expected_s.unsqueeze(-1)).clamp(-7,7).to(torch.int8)
                self.assertTrue(torch.equal(s,expected_s.T))
                self.assertTrue(torch.equal(unpack_weights(p),expected_q.reshape(73,896)))
                for m in (1,17,32):
                    x=torch.randn(m,896,device="cuda",dtype=torch.float16)
                    ref=packed_reference(torch,x,p,s,g,inv,idx)
                    got=linear(x,p,s,group_size=g,tile=(32,64,32,4,2),inverse_scale=inv)
                    self.assertTrue(bitwise(torch,got,ref),(g,m))

    def test_graph_replay(self):
        from isocline_infer.kernels.w4a8_triton import quantize_weights,linear
        from benchmarks.run_real_w4a8 import packed_reference
        from benchmarks.run_real_w8a8_gemm import bitwise
        with torch.inference_mode():
            x=torch.randn(16,896,device="cuda",dtype=torch.float16)
            w=torch.randn(72,896,device="cuda",dtype=torch.float16)
            for g in (16,32):
                p,s=quantize_weights(w,group_size=g)
                stream=torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    linear(x,p,s,group_size=g,tile=(16,64,32,4,2))
                torch.cuda.current_stream().wait_stream(stream)
                torch.cuda.synchronize()
                graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph,stream=stream):
                    got=linear(x,p,s,group_size=g,tile=(16,64,32,4,2))
                x.copy_(torch.randn_like(x))
                graph.replay()
                torch.cuda.synchronize()
                ref=packed_reference(torch,x,p,s,g,None,torch.arange(72,device="cuda"))
                self.assertTrue(bitwise(torch,got,ref))
                del graph,got


if __name__=="__main__":
    unittest.main()
