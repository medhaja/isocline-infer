import importlib.util
import unittest
from types import SimpleNamespace

from benchmarks.run_linux_mixed_parity import chunk_ranges,aggregate,padded_slots,compare,VARIANTS


class Host(unittest.TestCase):
    def test_bounded_stage_chunks(self):
        self.assertEqual(chunk_ranges(65),((0,32),(32,64),(64,65)))
        for n in (16,32,64,128,256):
            spans=chunk_ranges(n)
            self.assertEqual([i for a,b in spans for i in range(a,b)],list(range(n)))
            self.assertTrue(all(1<=b-a<=32 for a,b in spans))
        with self.assertRaises(ValueError):chunk_ranges(0)

    def test_summary_cannot_hide_drift(self):
        def rec(n,exact,bad):
            return {"variants":{"fused8":{"decode":dict(rows=n,exact_rows=exact,
                top1_mismatches=bad,max_abs_error=.03,max_relative_rmse=.001,
                min_cosine=.99999,reference_nll_sum=1.,candidate_nll_sum=1.1)}}}
        r=aggregate([rec(32,20,1),rec(16,16,0)],"fused8","decode")
        self.assertEqual(r["rows"],48)
        self.assertEqual(r["exact_rows"],36)
        self.assertEqual(r["top1_mismatches"],1)
        self.assertFalse(r["same_history_top1_exact"])
        self.assertFalse(r["bitwise_exact"])
        self.assertEqual(len(VARIANTS),4)
        with self.assertRaises(ValueError):aggregate([],"fused8","decode")


@unittest.skipUnless(importlib.util.find_spec("torch"),"PyTorch required")
class Tensor(unittest.TestCase):
    def test_ragged_slot_expansion(self):
        import torch
        meta=SimpleNamespace(table=torch.tensor([[3,8],[7,-1]]),lengths=torch.tensor([18,5]))
        slots,valid=padded_slots(torch,meta)
        slots=slots.view(2,32)
        self.assertEqual(slots[0,:18].tolist(),list(range(48,64))+[128,129])
        self.assertEqual(slots[1,:5].tolist(),list(range(112,117)))
        self.assertTrue(torch.equal(valid.sum(1),meta.lengths))
        self.assertTrue((slots[0,18:]==48).all() and (slots[1,5:]==112).all())

    def test_decode_and_prefill_metrics(self):
        import torch
        a=torch.tensor([[4.,3.,2.],[1.,3.,2.],[1.,2.,3.]])
        b=a.clone();b[1]=torch.tensor([1.,2.,3.])
        segments=[SimpleNamespace(request_id=str(i),past_length=12,query_length=1) for i in range(3)]
        d=compare(torch,a,b,segments,2)
        self.assertEqual(d["decode"]["top1_mismatches"],1)
        self.assertEqual(d["prefill"]["top1_mismatches"],0)
        self.assertEqual(d["decode"]["details"][0]["request_id"],"1")
        self.assertEqual(d["decode"]["details"][0]["reference_margin"],1.)

@unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("triton"),
                     "PyTorch and Triton required")
class GPU(unittest.TestCase):
    def test_candidate_routes_over_chunk_boundary(self):
        import torch
        from unittest.mock import patch
        from isocline_infer.models.block_table_decode import BlockTableDecode
        from isocline_infer.memory.paged_cache import PagedKVCache
        from isocline_infer.models.native_decode import decode_attention
        from isocline_infer.models.paged_attention import grouped_attention
        from benchmarks.run_linux_mixed_parity import dispatch
        if not torch.cuda.is_available() or torch.cuda.get_device_capability(0)!=(8,6):
            self.skipTest("SM86 required")
        with torch.inference_mode(),patch.dict("os.environ",{"ISOCLINE_INFER_ATTENTION_PRECISION":"legacy"}):
            torch.manual_seed(60)
            cfg=SimpleNamespace(num_hidden_layers=1,num_key_value_heads=2,head_dim=64)
            cache=PagedKVCache(cfg,num_blocks=256,block_size=16,device="cuda",dtype=torch.float16)
            cache.keys.normal_(0,.25);cache.values.normal_(0,.25)
            n=33
            table=torch.arange(n*4,device="cuda",dtype=torch.long).view(n,4)
            lengths=33+torch.arange(n,device="cuda",dtype=torch.long)%16
            meta=BlockTableDecode(table,lengths,ragged=True)
            q=torch.randn((1,14,n,64),device="cuda",dtype=torch.float16)*.25
            slots,valid=padded_slots(torch,meta)
            ref=[]
            for i in range(n):
                k,v=cache.gather(0,slots.view(n,64)[i,:int(lengths[i])])
                ref.append(grouped_attention(q[:,:,i:i+1,:],k,v))
            ref=torch.cat(ref,dim=2)
            for name in VARIANTS:
                got=dispatch(torch,name,q,cache,0,meta,(slots,valid),decode_attention)
                self.assertEqual(got.shape,ref.shape)
                self.assertTrue(bool(torch.isfinite(got).all()))
                rel=((got.float()-ref.float()).square().mean()/ref.float().square().mean()).sqrt()
                self.assertLess(rel.item(),.01)

if __name__=="__main__":
    unittest.main()
