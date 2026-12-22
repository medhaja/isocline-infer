import importlib.util
import unittest

from benchmarks.run_linux_greedy_head import parse_cases,bracket,rank


class HeadPolicy(unittest.TestCase):
    def test_cases(self):
        self.assertEqual(parse_cases(["64:256","256:512"]),((64,256),(256,512)))
        for bad in ([],["32:256"],["64:256","64:256"]):
            with self.assertRaises(ValueError):
                parse_cases(bad)

    def test_brackets_and_rank(self):
        t=lambda ms:dict(median_ms=ms)
        c=bracket(t(2.),t(2.1),t(1.5))
        self.assertTrue(c["stable"])
        self.assertAlmostEqual(c["speedup"],2/1.5)
        self.assertFalse(bracket(t(2),t(3),t(1.5))["stable"])
        with self.assertRaises(ValueError):
            bracket(t(0),t(2),t(1))
        def row(numerics=True,speedup=1.2,stable=True):
            return dict(status="ok",qualified_numerics=numerics,
                        comparison=dict(stable=stable,speedup=speedup))
        def sweep(a,b):
            return dict(candidates=dict(a=a,b=b))
        self.assertEqual(rank([sweep(row(),row(False)),sweep(row(),row())]),
                         [dict(name="a",min_speedup=1.2)])
        self.assertEqual(rank([sweep(row(),row(False)),sweep(row(speedup=1.04),row())]),[])


@unittest.skipUnless(importlib.util.find_spec("torch"),"PyTorch unavailable")
class HeadGPU(unittest.TestCase):
    def setUp(self):
        import torch
        if not torch.cuda.is_available() or torch.cuda.get_device_capability(0)!=(8,6):
            self.skipTest("SM86 CUDA required")

    def test_tiled_argmax_first_index_ties(self):
        import torch
        from isocline_infer.kernels.fused_greedy_head import tiled_argmax,ARGMAX_TILES
        from benchmarks.run_linux_greedy_head import winner_metrics
        with torch.inference_mode():
            x=torch.full((5,4101),-10.,device="cuda",dtype=torch.float16)
            x[0,1023]=x[0,4096]=-2.
            x[1,4100]=-1.
            x[2,0]=x[2,2048]=4.
            x[3,:]=-1.
            x[4,4095]=x[4,4100]=0.
            for tile in ARGMAX_TILES:
                ids,scores=tiled_argmax(x,tile=tile)
                self.assertEqual(ids.tolist(),[1023,4100,0,0,4095])
                m=winner_metrics(torch,x,ids,scores)
                self.assertTrue(m["exact_ids"] and m["exact_scores"])
            with self.assertRaises(ValueError):
                tiled_argmax(x,tile=31)

    def test_integer_exact_projection_with_tail_and_ties(self):
        import torch
        from isocline_infer.kernels.fused_greedy_head import fused_greedy_head,TILES
        from benchmarks.run_linux_greedy_head import winner_metrics
        with torch.inference_mode():
            torch.manual_seed(29)
            x=torch.randint(-2,3,(17,65),device="cuda").half()
            w=torch.randint(-2,3,(291,65),device="cuda").half()
            x[0].fill_(1)
            w[127].fill_(3);w[128].fill_(3);w[290].fill_(3)
            ref=torch.nn.functional.linear(x,w)
            self.assertEqual(int(ref[0].argmax()),127)
            for tile in (TILES[1],TILES[5]):
                ids,scores=fused_greedy_head(x,w,tile=tile)
                m=winner_metrics(torch,ref,ids,scores)
                self.assertTrue(m["exact_ids"] and m["exact_scores"])
            with self.assertRaises(ValueError):
                fused_greedy_head(x,w[:,1:])

    def test_graph_replay_refreshes_input(self):
        import torch
        from isocline_infer.kernels.fused_greedy_head import fused_greedy_head
        with torch.inference_mode():
            torch.manual_seed(30)
            x=torch.randint(-2,3,(16,64),device="cuda").half()
            w=torch.randint(-2,3,(257,64),device="cuda").half()
            stream=torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                fused_greedy_head(x,w)
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph,stream=stream):
                ids,scores=fused_greedy_head(x,w)
            for _ in range(3):
                x.copy_(torch.randint(-2,3,x.shape,device=x.device).half())
                graph.replay()
                ref_scores,ref_ids=torch.nn.functional.linear(x,w).max(-1)
                self.assertTrue(torch.equal(ids,ref_ids))
                self.assertTrue(torch.equal(scores,ref_scores))


if __name__=="__main__":
    unittest.main()
