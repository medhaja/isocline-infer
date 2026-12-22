import importlib.util
import unittest

from isocline_infer.models.packed_mlp import supported_rows
from benchmarks.run_linux_direct_block_ablation import qualify


class PackedMLPPolicy(unittest.TestCase):
    def test_exact_high_batch_policy(self):
        for rows in (64,128,256):
            self.assertTrue(supported_rows(rows))
        for rows in (0,1,32,63,65,127,129,255,257,512,4096):
            self.assertFalse(supported_rows(rows))

    def test_cannot_promote_nonexact_probe(self):
        def r(bitwise=True,mis=0):
            return dict(status="ok",quality=dict(diagnostic_gate=True,bitwise_exact=bitwise),
                        greedy_mismatches=mis,speedup=1.15)
        self.assertTrue(qualify([r(),r()],exact=True)["speed_qualified"])
        self.assertFalse(qualify([r(),r(False)],exact=True)["correctness_qualified"])
        self.assertFalse(qualify([r(),r(mis=1)],exact=True)["speed_qualified"])


@unittest.skipUnless(importlib.util.find_spec("torch"),"PyTorch unavailable")
class PackedMLPGPU(unittest.TestCase):
    def setUp(self):
        import torch
        if not torch.cuda.is_available() or torch.cuda.get_device_capability(0)!=(8,6):
            self.skipTest("SM86 CUDA required")

    def test_packed_native_activation_matches_original(self):
        import torch
        from isocline_infer.kernels.packed_swiglu import load_extension
        from isocline_infer.kernels.fused_swiglu import load_extension as original
        ext=load_extension()
        with torch.inference_mode():
            for rows in (1,3,64,128,256):
                x=torch.randn(rows,9728,device="cuda",dtype=torch.float16)*3
                g,u=x.split(4864,dim=-1)
                ref=original().forward(g.contiguous(),u.contiguous())
                out=ext.forward(x)
                self.assertTrue(torch.equal(out.view(torch.int16),ref.view(torch.int16)))
            with self.assertRaises(RuntimeError):
                ext.forward(x[:,:4864])

    def test_aliases_dispatch_and_graph(self):
        import torch
        from isocline_infer.models.mlp import SwiGLU
        from isocline_infer.kernels.packed_swiglu import load_extension
        from isocline_infer.kernels.fused_swiglu import load_extension as original
        torch.manual_seed(123)
        mlp=SwiGLU().cuda().half().eval().requires_grad_(False)
        with torch.no_grad():
            for m in (mlp.gate_proj,mlp.up_proj):
                m.weight.copy_(torch.randint(-1,2,m.weight.shape,device="cuda").half())
        names=set(mlp.state_dict())
        saved=[m.weight.detach().clone() for m in (mlp.gate_proj,mlp.up_proj)]
        mlp.pack_gate_up(load_extension())
        self.assertEqual(set(mlp.state_dict()),names)
        self.assertTrue(mlp._packed_gate_up_aliases_valid())
        for m,w in zip((mlp.gate_proj,mlp.up_proj),saved):
            self.assertTrue(torch.equal(m.weight,w))
        with torch.inference_mode():
            x=torch.randint(-1,2,(1,64,896),device="cuda").half()
            self.assertFalse(mlp._use_packed_gate_up(x))
            mlp._packed_gate_up_enabled=True
            self.assertTrue(mlp._use_packed_gate_up(x))
            self.assertFalse(mlp._use_packed_gate_up(x[:,:63]))
            def reference():
                return mlp.down_proj(original().forward(mlp.gate_proj(x),mlp.up_proj(x)))
            self.assertTrue(torch.equal(mlp(x),reference()))
            stream=torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                mlp(x)
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()
            g=torch.cuda.CUDAGraph()
            with torch.cuda.graph(g,stream=stream):
                out=mlp(x)
            for _ in range(2):
                x.copy_(torch.randint(-1,2,x.shape,device="cuda").half())
                g.replay()
                self.assertTrue(torch.equal(out,reference()))
            del g,out
        # Replacing original parameters invalidates packed aliases. Do not
        # mutate a captured model until its graph has been released.
        mlp.gate_proj.weight=torch.nn.Parameter(mlp.gate_proj.weight.detach().clone(),requires_grad=False)
        self.assertFalse(mlp._packed_gate_up_aliases_valid())
        with torch.inference_mode():
            self.assertFalse(mlp._use_packed_gate_up(x))
            calls=mlp._packed_gate_up_calls
            mlp(x)
            self.assertEqual(mlp._packed_gate_up_calls,calls)


if __name__=="__main__":
    unittest.main()
