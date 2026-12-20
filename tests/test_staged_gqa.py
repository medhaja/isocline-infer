import unittest
from benchmarks.run_real_attention_stages import aggregate,STAGES

try:
    import torch
    import triton
except ImportError:
    torch=None


class StageSummary(unittest.TestCase):
    def test_aggregate(self):
        zero=dict(exact=True,mismatch_elements=0,elements=100,max_abs=0.,relative_rmse=0.)
        rows=[dict(layer=i,**{name:dict(zero) for name in STAGES}) for i in range(24)]
        rows[7]["scores"].update(exact=False,mismatch_elements=2,max_abs=.01,relative_rmse=.001)
        result=aggregate(rows)
        self.assertEqual(result["scores"]["exact_layers"],23)
        self.assertEqual(result["scores"]["mismatch_elements"],2)
        self.assertEqual(result["scores"]["elements"],2400)
        self.assertEqual(result["staged"]["exact_layers"],24)
        with self.assertRaises(ValueError): aggregate(rows[:-1])


@unittest.skipIf(torch is None,"PyTorch/Triton unavailable")
class StageGPU(unittest.TestCase):
    def test_staged_math_and_replay(self):
        if not torch.cuda.is_available() or torch.cuda.get_device_capability(0)!=(8,6):
            self.skipTest("SM86 required")
        from isocline_infer.kernels.staged_gqa import (gather_one,direct_scores,direct_values,
            torch_scores,torch_probs,torch_values,score_direct,value_direct,staged_gqa)
        from benchmarks.run_paired_kv_gather import physical_metadata,SyntheticCache,reference_gather,errors
        torch.manual_seed(73)
        with torch.inference_mode():
            k=torch.randn(16384,2,64,device="cuda",dtype=torch.float16)
            v=torch.randn_like(k)
            cache=SyntheticCache(k.unsqueeze(0),v.unsqueeze(0))
            b,w=32,256
            q=torch.randn(1,b,14,64,device="cuda",dtype=torch.float16).transpose(1,2)
            slots,valid,_=physical_metadata(torch,b,w)
            for seed in (31,32):
                slots2,valid2,_=physical_metadata(torch,b,w,seed=seed,ragged=(seed==31))
                slots.copy_(slots2)
                valid.copy_(valid2)
                rk,rv=reference_gather(cache,0,slots,b,w)
                self.assertTrue(torch.equal(gather_one(k,slots,b,w),rk))
                self.assertTrue(torch.equal(gather_one(v,slots,b,w),rv))
                rs=torch_scores(q,rk,valid)
                ds=direct_scores(q,k,slots,valid)
                active=valid[:,None,None,None,:].expand_as(rs)
                self.assertTrue(torch.equal(rs[~active],ds[~active]))
                self.assertLessEqual(errors(torch,rs[active],ds[active])["relative_rmse"],.002)
                rp=torch_probs(rs)
                ref=torch_values(rp,rv)
                self.assertLessEqual(errors(torch,ref,direct_values(rp,v,slots,valid))["relative_rmse"],.002)
                for fn in (staged_gqa,score_direct,value_direct):
                    self.assertLessEqual(errors(torch,ref,fn(q,k,v,slots,valid))["relative_rmse"],.002)
            stream=torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                staged_gqa(q,k,v,slots,valid)
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()
            g=torch.cuda.CUDAGraph()
            with torch.cuda.graph(g,stream=stream):
                actual=staged_gqa(q,k,v,slots,valid)
            slots2,valid2,_=physical_metadata(torch,b,w,seed=77)
            slots.copy_(slots2)
            valid.copy_(valid2)
            q.copy_(torch.randn_like(q))
            g.replay()
            torch.cuda.synchronize()
            rk,rv=reference_gather(cache,0,slots,b,w)
            ref=torch_values(torch_probs(torch_scores(q,rk,valid)),rv)
            self.assertLessEqual(errors(torch,ref,actual)["relative_rmse"],.002)
