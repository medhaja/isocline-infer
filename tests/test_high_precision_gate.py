import importlib.util
import unittest
from types import SimpleNamespace
from benchmarks.run_linux_high_precision_gate import PROFILES,tile_for,check_counts
from benchmarks.run_linux_high_batch_w8a8 import timing_gate,override


class Host(unittest.TestCase):
    def test_fixed_tiles(self):
        self.assertEqual(tile_for("compensated",128),(32,64,64,4,3))
        self.assertEqual(tile_for("compensated",256),(64,64,64,4,3))
        self.assertEqual(tile_for("fp16_fused",128),(32,64,32,4,3))
        with self.assertRaises(ValueError):
            tile_for("compensated",64)

    def test_capture_counts_and_timing(self):
        for name in PROFILES:
            self.assertTrue(check_counts([[0 if name=="reference" else 6,0]]*24,name,2))
        self.assertFalse(check_counts([[6,1]]*24,"compensated",2))
        self.assertFalse(check_counts([[5,0]]*24,"fp16_fused",2))
        def sweep(a,b,c):
            return {k:dict(status="ok",executor_output_tps=v) for k,v in zip(PROFILES,(a,b,c))}
        self.assertTrue(timing_gate([sweep(100,110,120),sweep(101,111,120)],"compensated",profiles=PROFILES)["speed_qualified"])
        self.assertFalse(timing_gate([sweep(100,110,120),sweep(100,110,101)],"compensated",profiles=PROFILES)["speed_qualified"])

    def test_scoped_override_custom_profiles(self):
        class Cache:
            def __init__(self):self.mlp=SimpleNamespace(forward=lambda x:x)
            def run(self,x,profile,rows,counter):
                counter[0]+=1
                return (x,profile,rows)
        c=Cache();counts=[[0,0]]
        original=c.mlp.forward
        with override([c],"compensated",128,counts,profiles=PROFILES):
            self.assertEqual(c.mlp.forward(3),(3,"compensated",128))
        self.assertIs(c.mlp.forward,original)
        self.assertEqual(counts,[[1,0]])


@unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("triton"),
                     "PyTorch and Triton required")
class GPU(unittest.TestCase):
    def test_both_profiles_restore_and_replay(self):
        import torch
        from isocline_infer.models.mlp import SwiGLU
        from isocline_infer.kernels.packed_swiglu import load_extension
        from benchmarks.run_linux_high_precision_gate import PreparedGate
        if not torch.cuda.is_available() or torch.cuda.get_device_capability(0)!=(8,6):
            self.skipTest("SM86 required")
        torch.manual_seed(744)
        mlp=SwiGLU().cuda().half().eval().requires_grad_(False)
        mlp.pack_gate_up(load_extension())
        with torch.no_grad():
            cache=PreparedGate(torch,mlp,torch.linspace(.8,1.2,896,device="cuda"))
        self.assertTrue(cache.valid())
        original=mlp.forward
        x=torch.randn(1,128,896,device="cuda",dtype=torch.float16)*.1
        with torch.inference_mode():
            for profile in PROFILES[1:]:
                counts=[[0,0]]
                with override([cache],profile,128,counts,profiles=PROFILES):
                    stream=torch.cuda.Stream()
                    stream.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(stream):
                        mlp(x)
                    torch.cuda.current_stream().wait_stream(stream)
                    torch.cuda.synchronize()
                    graph=torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph,stream=stream):
                        y=mlp(x)
                    for _ in range(2):
                        x.normal_(0,.1)
                        graph.replay()
                        expected=cache.run(x,profile,128,[0,0])
                        self.assertTrue(torch.equal(y,expected))
                        self.assertTrue(bool(torch.isfinite(y).all()))
                    del graph,y
                self.assertEqual(counts,[[2,0]])
                self.assertEqual(mlp.forward,original)
            self.assertTrue(torch.equal(mlp(x),original(x)))
        with torch.no_grad():
            mlp.gate_proj.weight.add_(1)
        self.assertFalse(cache.valid())
