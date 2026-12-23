import importlib.util
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from isocline_infer.models.mixed_prefill import FLAG,plan
from isocline_infer.engine.packed_metadata import plan_mixed_direct
from test_mixed_block_attention import fixture,FLAGS as MIXED_FLAGS
from test_packed_batch_metadata_host import State,Cache

FLAGS={**MIXED_FLAGS,FLAG:"1","ISOCLINE_INFER_BATCH_PREFILL":"off",
       "ISOCLINE_INFER_PREFILL_ATTENTION":"reference","ISOCLINE_INFER_ATTENTION_PRECISION":"legacy"}


def extended(end):
    items=fixture()
    # Last prefill is historical; distinct physical blocks, deliberately reversed.
    count=min(128,end)
    blocks=list(reversed(range(900,900+(end+15)//16)))
    items[-1]=SimpleNamespace(state=State("long",end-count,blocks),
                              token_ids=[37]*count,is_decode=False)
    return items


class Host(unittest.TestCase):
    def test_tile_plan_preserves_request_and_partial_tiles(self):
        with patch.dict("os.environ",FLAGS):
            for end in (64,128,256,512):
                items=extended(end)
                self.assertEqual(plan_mixed_direct(Cache(),items)[0],24)
                table,desc,tiles,n,nb,total=plan(Cache(),items,24)
                self.assertEqual(n,4)
                self.assertEqual(total,sum(len(i.token_ids) for i in items[24:]))
                cursor=0
                for r,item in enumerate(items[24:]):
                    count=len(item.token_ids);past=item.state.length
                    self.assertEqual(desc[3*r:3*r+3],[cursor,past,count])
                    self.assertEqual(table[r*nb:r*nb+len(item.state.block_table)],item.state.block_table)
                    self.assertEqual(table[r*nb+len(item.state.block_table):(r+1)*nb],
                        [-1]*(nb-len(item.state.block_table)))
                    tile_offsets=[tiles[i+1] for i in range(0,len(tiles),2) if tiles[i]==r]
                    self.assertEqual(tile_offsets,list(range(0,count,16)))
                    cursor+=count

    def test_opt_in_rejects_conflicting_shapes(self):
        items=fixture()
        with patch.dict("os.environ",{**FLAGS,FLAG:"0"}):
            self.assertIsNone(plan(Cache(),items,24))
        with patch.dict("os.environ",{**FLAGS,"ISOCLINE_INFER_BATCH_PREFILL":"reference"}):
            self.assertIsNone(plan(Cache(),items,24))
        with patch.dict("os.environ",FLAGS):
            self.assertIsNone(plan(Cache(),items,0))
            self.assertIsNone(plan(Cache(),extended(513),24))
            items[-1].is_decode=True
            self.assertIsNone(plan(Cache(),items,24))


@unittest.skipUnless(importlib.util.find_spec("torch"),"PyTorch required")
class Metadata(unittest.TestCase):
    def test_suffix_flat_views_do_not_modify_original(self):
        import torch
        from isocline_infer.engine.packed_metadata import build_packed_batch
        items=extended(512)
        with patch.dict("os.environ",{**FLAGS,FLAG:"0"}):
            plain,n=build_packed_batch(Cache(),items,"cpu",allow_mixed_block_table=True)
        with patch.dict("os.environ",FLAGS):
            got,m=build_packed_batch(Cache(),items,"cpu",allow_mixed_block_table=True)
            p=plan(Cache(),items,24)
        self.assertIsNone(plain.mixed_prefill_metadata)
        meta=got.mixed_prefill_metadata
        self.assertEqual(m-n,sum(len(x) for x in p[:3]))
        for k in ("input_ids","positions","write_slots","last_indices"):
            self.assertTrue(torch.equal(getattr(plain,k),getattr(got,k)))
        self.assertTrue(torch.equal(plain.mixed_block_decode_metadata.table,
                                    got.mixed_block_decode_metadata.table))
        self.assertEqual(meta.table.flatten().tolist(),p[0])
        self.assertEqual(meta.descriptors.flatten().tolist(),p[1])
        self.assertEqual(meta.tiles.flatten().tolist(),p[2])
        self.assertEqual(meta.tokens,p[-1])


@unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("triton"),
                     "PyTorch and Triton required")
class GPU(unittest.TestCase):
    def test_causal_direct_prefill_and_mixed_integration(self):
        import torch
        from isocline_infer.engine.packed_metadata import build_packed_batch
        from isocline_infer.models.attention import Attention
        from isocline_infer.models.paged_attention import grouped_attention
        from isocline_infer.memory.paged_cache import PagedKVCache
        from isocline_infer.kernels.mixed_prefill_gqa import mixed_prefill_gqa
        if not torch.cuda.is_available() or torch.cuda.get_device_capability(0)!=(8,6):
            self.skipTest("SM86 required")
        with torch.inference_mode(),patch.dict("os.environ",FLAGS):
            torch.manual_seed(421)
            cfg=SimpleNamespace(num_hidden_layers=1,num_key_value_heads=2,head_dim=64)
            cache=PagedKVCache(cfg,num_blocks=1024,block_size=16,device="cuda",dtype=torch.float16)
            cache.keys.normal_(0,.25);cache.values.normal_(0,.25)
            module=Attention().to(device="cuda",dtype=torch.float16).eval()
            for end in (128,256,512):
                items=extended(end)
                got,_=build_packed_batch(Cache(),items,"cuda",allow_mixed_block_table=True)
                meta=got.mixed_prefill_metadata
                q=torch.randn((1,14,meta.tokens,64),device="cuda",dtype=torch.float16)*.25
                refs=[]
                for s in got.segments[24:]:
                    k,v=cache.gather(0,s.read_slots)
                    refs.append(grouped_attention(q[:,:,s.start-24:s.end-24,:],k,v))
                ref=torch.cat(refs,dim=2)
                actual=mixed_prefill_gqa(q,cache.keys[0],cache.values[0],meta)
                self.assertTrue(bool(torch.isfinite(actual).all()))
                rel=((actual.float()-ref.float()).square().mean()/ref.float().square().mean()).sqrt()
                self.assertLess(rel.item(),.01)
                # Perturb last token's V; preceding queries and all other
                # requests cannot see it, but final query must change.
                final_slot=int(got.segments[-1].read_slots[-1])
                block,offset=divmod(final_slot,16)
                cache.values[0,block,offset].add_(4)
                changed=mixed_prefill_gqa(q,cache.keys[0],cache.values[0],meta)
                self.assertTrue(torch.equal(changed[:,:,:-1],actual[:,:,:-1]))
                self.assertFalse(torch.equal(changed[:,:,-1],actual[:,:,-1]))
                cache.values[0,block,offset].sub_(4)
                with patch.dict("os.environ",{FLAG:"0"}):
                    baseline,_=build_packed_batch(Cache(),items,"cuda",allow_mixed_block_table=True)
                x=torch.randn((1,got.num_tokens,896),device="cuda",dtype=torch.float16)*.25
                ref=module.forward_batch(x,cache,0,baseline)
                keys=cache.keys.clone();values=cache.values.clone()
                actual=module.forward_batch(x,cache,0,got)
                self.assertTrue(torch.equal(keys,cache.keys))
                self.assertTrue(torch.equal(values,cache.values))
                self.assertTrue(torch.equal(ref[:,:24],actual[:,:24]))
                rel=((actual[:,24:].float()-ref[:,24:].float()).square().mean()/
                     ref[:,24:].float().square().mean()).sqrt()
                self.assertLess(rel.item(),.01)

if __name__=="__main__":
    unittest.main()
