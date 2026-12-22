import importlib.util
from types import SimpleNamespace
import unittest

from benchmarks.run_linux_high_batch_w8a8 import check_counts,override,timing_gate,quality_gate


class Host(unittest.TestCase):
    def test_capture_proof(self):
        self.assertTrue(check_counts([[6,0]]*24,"gate",2))
        self.assertTrue(check_counts([[3,3]]*24,"both",1))
        self.assertTrue(check_counts([[0,0]]*24,"reference",2))
        self.assertFalse(check_counts([[6,0]]*23+[[5,0]],"gate",2))
        self.assertFalse(check_counts([[6,6]]*24,"gate",2))

    def test_restoration_and_scoped_counts(self):
        class Fake:
            def __init__(self):
                self.mlp=SimpleNamespace(forward=lambda x:x+1)
            def run(self,x,profile,rows,counter):
                counter[0]+=1
                if profile=="both":
                    counter[1]+=1
                return x+2
        caches=[Fake(),Fake()]
        counts=[[0,0],[0,0]]
        original=[c.mlp.forward for c in caches]
        with self.assertRaisesRegex(RuntimeError,"cleanup"):
            with override(caches,"gate",128,counts):
                self.assertEqual([c.mlp.forward(1) for c in caches],[3,3])
                raise RuntimeError("cleanup")
        self.assertEqual(counts,[[1,0],[1,0]])
        self.assertEqual([c.mlp.forward for c in caches],original)
        with override(caches,"reference",256,counts):
            self.assertEqual([c.mlp.forward(1) for c in caches],[2,2])
        self.assertEqual(counts,[[1,0],[1,0]])

    def test_timing_stability_and_quality(self):
        def sweep(ref,gate,both):
            return {k:dict(status="ok",executor_output_tps=v)
                    for k,v in zip(("reference","gate","both"),(ref,gate,both))}
        self.assertTrue(timing_gate([sweep(100,140,150),sweep(102,142,151)],"gate")["speed_qualified"])
        self.assertFalse(timing_gate([sweep(100,140,150),sweep(200,280,300)],"gate")["speed_qualified"])
        self.assertFalse(timing_gate([sweep(100,140,150),sweep(100,103,150)],"gate")["speed_qualified"])
        full=dict(rows=12,diagnostic_gate=True)
        m=dict(rows=128,mismatches=0,nll_delta=.005)
        self.assertTrue(quality_gate(full,m,expected_unique=12,expected_rows=128))
        self.assertFalse(quality_gate(full,dict(m,mismatches=1),expected_unique=12,expected_rows=128))
        self.assertFalse(quality_gate(dict(full,rows=11),m,expected_unique=12,expected_rows=128))


@unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("triton"),
                     "PyTorch and Triton required")
class GPU(unittest.TestCase):
    def test_scoped_graph_parity(self):
        import torch
        from benchmarks.run_linux_high_batch_w8a8 import PreparedMLP,GATE_TILE
        from isocline_infer.models.mlp import SwiGLU
        from isocline_infer.kernels.w8a8_fused_swiglu import fused_gate_up
        from isocline_infer.kernels.w8a8_intmm import intmm
        if not torch.cuda.is_available() or torch.cuda.get_device_capability(0)!=(8,6):
            self.skipTest("SM86 required")
        torch.manual_seed(721)
        mlp=SwiGLU().cuda().half().eval().requires_grad_(False)
        with torch.no_grad():
            p=PreparedMLP(torch,mlp,torch.ones(896,device="cuda"),torch.ones(4864,device="cuda"))
        x=torch.randn(1,128,896,device="cuda",dtype=torch.float16)*.1
        counts=[[0,0]]
        with torch.inference_mode():
            ref=mlp(x)
            original=mlp.forward
            for profile in ("gate","both"):
                with override([p],profile,128,counts):
                    stream=torch.cuda.Stream()
                    stream.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(stream):
                        mlp(x)
                    torch.cuda.current_stream().wait_stream(stream)
                    torch.cuda.synchronize()
                    g=torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g,stream=stream):
                        y=mlp(x)
                    for _ in range(2):
                        x.normal_(0,.1)
                        g.replay()
                        gate=fused_gate_up(x,p.gw,p.gs,tile=GATE_TILE,inverse_scale=p.gi)
                        expected=intmm(gate,p.dw,p.ds,inverse_scale=p.di) if profile=="both" else mlp.down_proj(gate)
                        self.assertTrue(torch.equal(y,expected))
                        self.assertTrue(bool(torch.isfinite(y).all()))
                    del g,y
                self.assertEqual(mlp.forward,original)
            self.assertEqual(counts,[[4,2]])
            self.assertTrue(torch.equal(mlp(x),original(x)))
            self.assertEqual(ref.shape,(1,128,896))
