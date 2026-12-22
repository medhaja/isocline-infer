"""Host ranking policy plus GPU arithmetic, tail and CUDA graph checks."""
import copy
import importlib.util
import unittest

from benchmarks.run_linux_fused_mlp import rank_stage


class Policy(unittest.TestCase):
    def test_rank_requires_every_layer_and_sweep(self):
        def row(precision, exact=True):
            metric=dict(bitwise_exact=exact,relative_rmse=0.001,
                        max_row_relative_rmse=0.002,min_cosine=0.999)
            return dict(status="ok",precision=precision,
                        comparison=dict(stable=True,speedup=1.12),
                        panels=[dict(stage=metric,mlp=metric)]*2)
        candidates=dict(fp16=row("fp16"),approx=row("fp16",False),
                        int8=row("w8a8",False))
        layers=[dict(gate=dict(sweeps=[dict(candidates=copy.deepcopy(candidates))
                                      for _ in range(2)])) for _ in range(3)]
        result=rank_stage(layers,"gate")
        self.assertEqual([r["name"] for r in result["fp16_exact"]],["fp16"])
        self.assertEqual([r["name"] for r in result["w8a8_speed_only"]],["int8"])
        layers[-1]["gate"]["sweeps"][1]["candidates"]["fp16"]["comparison"]["speedup"]=1.04
        self.assertEqual(rank_stage(layers,"gate")["fp16_exact"],[])
        layers[0]["gate"]["sweeps"][0]["candidates"]["int8"]["status"]="unavailable"
        self.assertEqual(rank_stage(layers,"gate")["w8a8_speed_only"],[])

    def test_incomplete_sweeps(self):
        self.assertEqual(rank_stage([dict(down=dict(sweeps=[]))],"down"),
                         dict(fp16_exact=[],w8a8_speed_only=[]))


@unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("triton"),
                     "PyTorch and Triton required")
class GPU(unittest.TestCase):
    def setUp(self):
        import torch
        if not torch.cuda.is_available() or torch.cuda.get_device_capability(0)!=(8,6):
            self.skipTest("SM86 CUDA required")
        torch.manual_seed(42)

    def test_gate_tails_tensor_core(self):
        import torch
        from isocline_infer.kernels.fused_fp16_mlp import fused_gate_up,GATE_TILES
        with torch.inference_mode():
            x=torch.randint(-1,2,(1,35,65),device="cuda").half()
            w=torch.randint(-1,2,(134,65),device="cuda").half()
            g,u=torch.nn.functional.linear(x,w).chunk(2,dim=-1)
            ref=(g.float()/(1+torch.exp(-g.float()))).half()*u
            for tile in (GATE_TILES[0],GATE_TILES[-1]):
                out,h=fused_gate_up(x,w,tile=tile,return_kernel=True)
                torch.testing.assert_close(out,ref,atol=0.005,rtol=0.002)
                self.assertIn("mma.sync",h.asm["ptx"])

    def test_splitk_tails_tensor_core(self):
        import torch
        from isocline_infer.kernels.fused_fp16_mlp import splitk_down,DOWN_TILES
        with torch.inference_mode():
            x=torch.randint(-1,2,(35,257),device="cuda").half()
            w=torch.randint(-1,2,(67,257),device="cuda").half()
            ref=torch.nn.functional.linear(x,w)
            for tile in (DOWN_TILES[0],DOWN_TILES[-1]):
                out,h=splitk_down(x,w,tile=tile,return_kernel=True)
                self.assertTrue(torch.equal(out,ref))
                self.assertIn("mma.sync",h.asm["ptx"])

    def test_graph_input_refresh(self):
        import torch
        from isocline_infer.kernels.fused_fp16_mlp import splitk_down,fused_gate_up
        with torch.inference_mode():
            x=torch.randint(-1,2,(1,35,65),device="cuda").half()
            w=torch.randint(-1,2,(134,65),device="cuda").half()
            d=torch.randint(-1,2,(41,67),device="cuda").half()
            stream=torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                splitk_down(fused_gate_up(x,w),d)
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph,stream=stream):
                out=splitk_down(fused_gate_up(x,w),d)
            for _ in range(2):
                x.copy_(torch.randint(-1,2,x.shape,device="cuda").half())
                graph.replay()
                eager=splitk_down(fused_gate_up(x,w),d)
                self.assertTrue(torch.equal(out,eager))
            del graph,out
