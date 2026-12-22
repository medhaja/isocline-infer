import importlib.util
import unittest
from benchmarks.run_linux_shortlist_graph import fallback_plan,proof,compare_greedy


class Host(unittest.TestCase):
    def test_refinement_accounting(self):
        flags=[True]*62+[False]*2
        e=dict(clear=flags,**fallback_plan(flags,"refined"),initial_uncertain=10,
               active_tiles=12,total_tiles=80)
        stats=dict(capture_calls=3,events=[e]*2)
        self.assertTrue(proof(stats,"refined",64,2))
        bad=dict(e,initial_uncertain=1)
        self.assertFalse(proof(dict(stats,events=[bad]*2),"refined",64,2))
        bad=dict(e,active_tiles=81)
        self.assertFalse(proof(dict(stats,events=[bad]*2),"refined",64,2))
        ref=[[0]*64,[0]*64]
        q=compare_greedy(ref,dict(greedy=ref,shortlist=stats),12)
        self.assertEqual(q["initial_uncertain_rows"],20)
        self.assertEqual(q["uncertain_rows"],4)
        self.assertEqual(q["fp16_projection_rows"],4)
        self.assertEqual(q["active_refinement_tiles"],24)
        self.assertEqual(q["total_refinement_tiles"],160)


@unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("triton"),
                     "PyTorch and Triton required")
class GPU(unittest.TestCase):
    def setUp(self):
        import torch
        if not torch.cuda.is_available() or torch.cuda.get_device_capability(0)!=(8,6):
            self.skipTest("SM86 required")
        torch.manual_seed(202)

    def test_pruned_tiles_and_ties(self):
        import torch
        from isocline_infer.kernels.shortlist_refinement import refine
        with torch.inference_mode():
            m,n,k=17,1153,65
            x=torch.ones(m,k,device="cuda",dtype=torch.float16)
            w=torch.randint(-1,2,(n,k),device="cuda").half()
            w[129]=4;w[257]=4
            orig=torch.full((m,),129,device="cuda",dtype=torch.long)
            value=torch.full((m,),260,device="cuda",dtype=torch.float16)
            clear=torch.zeros(m,device="cuda",dtype=torch.bool)
            clear[0]=True
            nt=(n+127)//128
            upper=torch.full((m,nt*2),100.,device="cuda",dtype=torch.float32)
            upper[:,2]=300.;upper[:,4]=300.
            lower=torch.full((m,),259.,device="cuda",dtype=torch.float32)
            wn=w.float().norm(dim=-1)
            xn=x.float().norm(dim=-1)
            bounds=(upper,lower,xn,128)
            ids,scores,after,stats,total,h=refine(x,w,wn,orig,value,clear,bounds,return_kernel=True)
            self.assertTrue(bool((ids==129).all()))
            self.assertTrue(bool((scores==260).all()))
            self.assertTrue(bool(after[0]))
            self.assertFalse(bool(after[1:].any()))
            self.assertEqual(stats.tolist(),[16,4])
            self.assertEqual(total,2*nt)
            self.assertIn("mma.sync",h.asm["ptx"])
            w[257]=5
            upper[:,4]=400.
            clear.fill_(False)
            wn=w.float().norm(dim=-1)
            ids,scores,after,stats,total=refine(x,w,wn,orig,value,clear,bounds)
            self.assertTrue(bool((ids==257).all()))
            self.assertTrue(bool((scores==325).all()))
            self.assertTrue(torch.equal(ids,torch.nn.functional.linear(x,w).argmax(dim=-1)))
            self.assertTrue(bool(after.all()))

    def test_graph_refresh(self):
        import torch
        from isocline_infer.kernels.shortlist_refinement import refined_head
        from isocline_infer.kernels.shortlist_greedy_head import prepare_weight
        with torch.inference_mode():
            x=torch.ones(17,65,device="cuda",dtype=torch.float16)
            w=torch.randint(-1,2,(1153,65),device="cuda").half()
            w[100]=4;w[120]=-4
            pack=prepare_weight(w)
            stream=torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                refined_head(x,w,pack,shortlist=8)
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph,stream=stream):
                ids,scores,clear,stats,total=refined_head(x,w,pack,shortlist=8)
            for sign,expected in ((-1,120),(1,100)):
                x.fill_(sign)
                graph.replay()
                self.assertTrue(bool((ids==expected).all()))
                self.assertTrue(bool((scores==260).all()))
                self.assertTrue(bool(clear.all()))
            del graph,ids,scores,clear,stats
