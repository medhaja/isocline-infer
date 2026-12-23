import importlib.util
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from benchmarks.run_linux_dynamic_scheduler import BUDGET_PROFILES,profile_settings
from isocline_infer.models.mixed_prefill import plan,leading_decode,FLAG,EXTENDED_FLAG
from isocline_infer.engine.packed_metadata import plan_mixed_direct
from test_mixed_prefill_gqa import FLAGS,extended
from test_packed_batch_metadata_host import Cache,State

ON={**FLAGS,EXTENDED_FLAG:"1"}


def wide_items(prefix=0):
    items=extended(512)
    s=items[-1].state
    s.length=192
    items[-1].token_ids=[37]*320
    return items[:prefix]+items[24:]


class Host(unittest.TestCase):
    def test_budget_profiles_single_factor_and_bounds(self):
        self.assertEqual([profile_settings(128,p) for p in BUDGET_PROFILES],
                         [(1024,128,False),(1024,128,True),(2048,128,True),
                          (2048,256,True),(4096,512,True)])
        self.assertEqual([profile_settings(64,p)[0] for p in BUDGET_PROFILES],
                         [512,512,1024,1024,2048])
        self.assertEqual(profile_settings(256,BUDGET_PROFILES[-1])[0],4096)

    def test_cold_small_and_large_prefix(self):
        for n in (0,8,24):
            items=wide_items(n)
            with patch.dict("os.environ",ON):
                self.assertEqual(leading_decode(items),n)
                p=plan(Cache(),items,n)
                self.assertEqual(p[-1],sum(len(i.token_ids) for i in items[n:]))
                self.assertEqual(p[1][-2:], [192,320])
                self.assertEqual(p[2][-40:], [v for j in range(0,320,16) for v in (3,j)])
                self.assertEqual(bool(plan_mixed_direct(Cache(),items)),n>=16)
            with patch.dict("os.environ",{**ON,EXTENDED_FLAG:"0"}):
                self.assertIsNone(plan(Cache(),items,n))

    def test_4096_limit_and_true_prefill(self):
        items=[SimpleNamespace(state=State(str(i),0,list(range(i*32,(i+1)*32))),
                               token_ids=[1]*512,is_decode=False) for i in range(9)]
        with patch.dict("os.environ",ON):
            self.assertEqual(plan(Cache(),items[:8],0)[-1],4096)
            self.assertIsNone(plan(Cache(),items,0))
            items[0].is_decode=True
            self.assertIsNone(plan(Cache(),items[:8],0))
            self.assertIsNone(plan(Cache(),items[:8],1))
            tail=SimpleNamespace(state=State("tail",1,[11]),token_ids=[1],is_decode=False)
            self.assertIsNone(plan(Cache(),[tail],0))


@unittest.skipUnless(importlib.util.find_spec("torch"),"PyTorch required")
class Metadata(unittest.TestCase):
    def test_cold_and_small_prefix_own_flat_views(self):
        import torch
        from isocline_infer.engine.packed_metadata import build_packed_batch
        for n in (0,8,24):
            items=wide_items(n)
            with patch.dict("os.environ",{**ON,EXTENDED_FLAG:"0"}):
                old,k=build_packed_batch(Cache(),items,"cpu",allow_mixed_block_table=True)
            with patch.dict("os.environ",ON):
                new,m=build_packed_batch(Cache(),items,"cpu",allow_mixed_block_table=True)
                p=plan(Cache(),items,n)
                excluded,_=build_packed_batch(Cache(),items,"cpu",allow_mixed_block_table=False)
            self.assertIsNone(old.mixed_prefill_metadata)
            self.assertIsNone(excluded.mixed_prefill_metadata)
            self.assertEqual(m-k,sum(len(x) for x in p[:3]))
            self.assertEqual(new.mixed_prefill_metadata.descriptors.flatten().tolist(),p[1])
            self.assertEqual(new.mixed_prefill_metadata.table.flatten().tolist(),p[0])
            self.assertEqual(new.mixed_prefill_metadata.tiles.flatten().tolist(),p[2])
            for name in ("input_ids","positions","write_slots","last_indices"):
                self.assertTrue(torch.equal(getattr(old,name),getattr(new,name)))


@unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("triton"),
                     "PyTorch and Triton required")
class GPU(unittest.TestCase):
    def test_cold_and_small_prefix_keep_order_and_cache(self):
        import torch
        from isocline_infer.engine.packed_metadata import build_packed_batch
        from isocline_infer.models.attention import Attention
        from isocline_infer.memory.paged_cache import PagedKVCache
        if not torch.cuda.is_available() or torch.cuda.get_device_capability(0)!=(8,6):
            self.skipTest("SM86 required")
        with torch.inference_mode(),patch.dict("os.environ",ON):
            torch.manual_seed(922)
            cfg=SimpleNamespace(num_hidden_layers=1,num_key_value_heads=2,head_dim=64)
            cache=PagedKVCache(cfg,num_blocks=1024,block_size=16,device="cuda",dtype=torch.float16)
            cache.keys.normal_(0,.25);cache.values.normal_(0,.25)
            model=Attention().to(device="cuda",dtype=torch.float16).eval()
            cases=[(n,wide_items(n)) for n in (0,8,24)]
            cases.append((0,[SimpleNamespace(state=State(str(i),0,list(range(i*32,(i+1)*32))),
                       token_ids=[1]*512,is_decode=False) for i in range(8)]))
            for n,items in cases:
                with patch.dict("os.environ",{EXTENDED_FLAG:"0"}):
                    ref_batch,_=build_packed_batch(Cache(),items,"cuda",allow_mixed_block_table=True)
                batch,_=build_packed_batch(Cache(),items,"cuda",allow_mixed_block_table=True)
                x=torch.randn((1,batch.num_tokens,896),device="cuda",dtype=torch.float16)*.25
                ref=model.forward_batch(x,cache,0,ref_batch)
                keys=cache.keys.clone();values=cache.values.clone()
                got=model.forward_batch(x,cache,0,batch)
                self.assertEqual(got.shape,ref.shape)
                self.assertTrue(bool(torch.isfinite(got).all()))
                self.assertTrue(torch.equal(cache.keys,keys))
                self.assertTrue(torch.equal(cache.values,values))
                self.assertTrue(torch.equal(got[:,:n],ref[:,:n]))
                a,b=got[:,n:].float(),ref[:,n:].float()
                self.assertLess(((a-b).square().mean()/b.square().mean()).sqrt().item(),.01)
