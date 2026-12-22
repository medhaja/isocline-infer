import importlib.util
import unittest
from benchmarks.run_linux_shortlist_head import numerical_gate,observed_rank


class Host(unittest.TestCase):
    def test_screening_policy(self):
        p=dict(finite=True,exact_ids=True,max_score_error=0.,screen_uncertain=0,clear_mismatches=0)
        self.assertTrue(numerical_gate([p]*4,require_clear=True))
        self.assertFalse(numerical_gate([p]*3,require_clear=True))
        uncertain=dict(p,screen_uncertain=1)
        self.assertFalse(numerical_gate([p]*3+[uncertain],require_clear=True))
        self.assertTrue(numerical_gate([p]*3+[uncertain],require_clear=False))
        self.assertFalse(numerical_gate([dict(p,clear_mismatches=1)]*4,require_clear=False))
        self.assertFalse(numerical_gate([dict(p,exact_ids=False)]*4,require_clear=False))
        row=dict(status="ok",observed_parity=True,qualified_numerics=False,
                 comparison=dict(stable=True,speedup=1.2))
        self.assertEqual(observed_rank([dict(candidates={"test":row})]*2),
                         [dict(name="test",min_speedup=1.2)])


@unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("triton"),
                     "PyTorch and Triton required")
class GPU(unittest.TestCase):
    def setUp(self):
        import torch
        if not torch.cuda.is_available() or torch.cuda.get_device_capability(0)!=(8,6):
            self.skipTest("SM86 required")
        torch.manual_seed(724)

    def test_winner_ties_and_tail(self):
        import torch
        from isocline_infer.kernels.shortlist_greedy_head import prepare_weight,shortlisted_head
        from benchmarks.run_linux_shortlist_head import screened_metrics
        with torch.inference_mode():
            x=torch.ones(17,65,device="cuda",dtype=torch.float16)
            w=torch.randint(-1,2,(1153,65),device="cuda").half()
            w[100]=4;w[101]=4
            pack=prepare_weight(w)
            ids,scores,clear,h=shortlisted_head(x,w,pack,shortlist=8,return_kernel=True)
            self.assertTrue(bool((ids==100).all()))
            self.assertFalse(bool(clear.any()))
            self.assertTrue(screened_metrics(torch,torch.nn.functional.linear(x,w),ids,scores,clear)["exact_scores"])
            self.assertIn("mma.sync",h.asm["ptx"])
            self.assertIn("s8",h.asm["ptx"])
            w[-1]=5
            pack=prepare_weight(w)
            ids,scores,clear=shortlisted_head(x,w,pack,shortlist=8)
            self.assertTrue(bool((ids==1152).all()))
            self.assertTrue(bool(clear.all()))
            self.assertTrue(bool((scores==325).all()))

    def test_graph_refresh(self):
        import torch
        from isocline_infer.kernels.shortlist_greedy_head import prepare_weight,shortlisted_head
        with torch.inference_mode():
            x=torch.ones(16,65,device="cuda",dtype=torch.float16)
            w=torch.randint(-1,2,(1153,65),device="cuda").half()
            w[100]=4;w[120]=-4
            scale=torch.linspace(.8,1.2,65,device="cuda")
            pack=prepare_weight(w,scale)
            inv=scale.reciprocal().contiguous()
            stream=torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                shortlisted_head(x,w,pack,inverse_scale=inv,shortlist=8)
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph,stream=stream):
                ids,scores,clear=shortlisted_head(x,w,pack,inverse_scale=inv,shortlist=8)
            for sign,expected in ((-1,120),(1,100)):
                x.fill_(sign)
                graph.replay()
                self.assertTrue(bool((ids==expected).all()))
                self.assertTrue(bool((scores==260).all()))
                self.assertTrue(bool(clear.all()))
            del graph,ids,scores,clear
