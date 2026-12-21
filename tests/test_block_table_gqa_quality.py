import importlib.util
import unittest

from benchmarks.run_block_table_gqa import parse_cases as parse_blocks
from benchmarks.run_linux_attention_quality import parse_cases,summarize,text_windows


class Policy(unittest.TestCase):
    def test_cases(self):
        self.assertEqual(parse_blocks(["64:256","256:512"]),((64,256),(256,512)))
        self.assertEqual(parse_cases(["128:1024"]),((128,1024),))
        for fn in (parse_blocks,parse_cases):
            for vals in (["1:256"],["64:64"],["64:256","64:256"],[]):
                self.assertRaises(ValueError,fn,vals)
        self.assertRaises(ValueError,parse_blocks,["128:1024"])

    def test_quality_gate(self):
        a=dict(rows=4,exact_rows=4,top1_mismatches=0,max_abs_error=0.,
               max_relative_rmse=0.,min_cosine=1.,reference_nll_sum=8.,candidate_nll_sum=8.)
        self.assertTrue(summarize([a,a])["diagnostic_gate"])
        self.assertTrue(summarize([a,a])["bitwise_exact"])
        for bad in (dict(a,top1_mismatches=1),dict(a,max_relative_rmse=.02),
                    dict(a,min_cosine=.99),dict(a,candidate_nll_sum=8.1)):
            self.assertFalse(summarize([bad])["diagnostic_gate"])

    def test_text_windows(self):
        class FakeTokenizer:
            def encode(self,text,add_special_tokens=False):
                return list(text.encode())
        rows=text_windows(FakeTokenizer(),512)
        self.assertEqual(len(rows),4)
        self.assertEqual(len({tuple(x) for x in rows}),4)
        self.assertTrue(all(len(x)==512 for x in rows))


@unittest.skipUnless(importlib.util.find_spec("torch"),"PyTorch unavailable")
class Device(unittest.TestCase):
    def test_block_kernel_ragged_and_fragmented(self):
        import torch
        if not torch.cuda.is_available() or torch.cuda.get_device_capability(0)!=(8,6):
            self.skipTest("SM86 CUDA required")
        from isocline_infer.kernels.block_table_gqa import block_table_gqa
        from benchmarks.run_block_table_gqa import metrics,reference
        with torch.inference_mode():
            torch.manual_seed(1234)
            for b,w in ((64,256),(128,512)):
                nb=w//16
                table=torch.randperm(b*nb,device="cuda").reshape(b,nb)
                lengths=torch.randint(w-15,w+1,(b,),device="cuda")
                k=torch.randn(b*nb,16,2,64,device="cuda",dtype=torch.float16)*.5
                v=torch.randn_like(k)*.5
                q=torch.randn(1,b,14,64,device="cuda",dtype=torch.float16).transpose(1,2)
                ref=reference(torch,q,k,v,table,lengths)
                for warps in (4,8):
                    out=block_table_gqa(q,k,v,table,lengths,warps=warps)
                    self.assertTrue(metrics(torch,ref,out)["passed"])
                with self.assertRaises(ValueError):
                    block_table_gqa(q,k,v,table,lengths,warps=2)

    def test_logit_diagnostics(self):
        import torch
        from benchmarks.run_linux_attention_quality import logit_metrics
        x=torch.tensor([[0.,1.,3.],[3.,2.,1.]])
        self.assertTrue(summarize([logit_metrics(torch,x,x,torch.tensor([2,0]))])["bitwise_exact"])
        y=x.flip(-1)
        self.assertFalse(summarize([logit_metrics(torch,x,y,torch.tensor([2,0]))])["diagnostic_gate"])


if __name__=="__main__":
    unittest.main()
