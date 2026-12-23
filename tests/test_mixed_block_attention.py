import importlib.util
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from isocline_infer.engine.packed_metadata import plan_mixed_direct,plan_metadata
from isocline_infer.models.block_table_decode import MIXED_FLAG,RAGGED_FLAG,DYNAMIC_FLAG
from benchmarks.run_linux_dynamic_scheduler import schedule_signature
from test_packed_batch_metadata_host import State,Cache

FLAGS={MIXED_FLAG:"1",RAGGED_FLAG:"1",DYNAMIC_FLAG:"1"}


def fixture(n=24):
    items=[]
    for i in range(n):
        past=160+i%16
        blocks=list(range(i*16,i*16+(past+16)//16))
        items.append(SimpleNamespace(state=State(str(i),past,blocks),
                                     token_ids=[11+i],is_decode=True))
    for i,(past,count) in enumerate(((0,32),(0,32),(48,33),(37,1))):
        base=max(512,n*16)+i*16
        state=State(f"prefill-{i}",past,list(range(base,base+(past+count+15)//16)))
        items.append(SimpleNamespace(state=state,token_ids=[37]*count,is_decode=False))
    return items


class Host(unittest.TestCase):
    def test_prefix_mapping_and_masked_tails(self):
        with patch.dict("os.environ",FLAGS):
            for n in (16,24,33,64,128):
                # Larger fixtures only exercise the host planner, no GPU KV access.
                items=fixture(n)
                rows,table,nb,lengths=plan_mixed_direct(Cache(),items)
                self.assertEqual(rows,n)
                self.assertEqual(nb,16)
                _,_,_,_,reads,specs=plan_metadata(Cache(),items)
                for i,(l,spec) in enumerate(zip(lengths,specs)):
                    ids=table[i*nb:(i+1)*nb]
                    blocks=(l+15)//16
                    self.assertEqual(ids[:blocks],items[i].state.block_table)
                    self.assertEqual(ids[blocks:],[-1]*(nb-blocks))
                    read=[p*16+j for p in ids[:blocks] for j in range(16)][:l]
                    self.assertEqual(read,reads[spec[-2]:spec[-2]+l])
    def test_opt_in_and_guarded_shapes(self):
        with patch.dict("os.environ",{**FLAGS,MIXED_FLAG:"0"}):
            self.assertIsNone(plan_mixed_direct(Cache(),fixture()))
        with patch.dict("os.environ",FLAGS):
            self.assertIsNone(plan_mixed_direct(Cache(),fixture(15)))
            items=fixture()
            self.assertIsNone(plan_mixed_direct(Cache(),items[:24]))
            self.assertIsNone(plan_mixed_direct(Cache(),items[24:]))
            self.assertIsNone(plan_mixed_direct(Cache(),items[:24]+items[-1:]))
            self.assertIsNone(plan_mixed_direct(Cache(),items[24:25]+items[:24]+items[25:]))
            items[1].token_ids.append(3)
            self.assertIsNone(plan_mixed_direct(Cache(),items))
            items=fixture()
            items[3].state.block_table.pop()
            self.assertRaises(ValueError,plan_mixed_direct,Cache(),items)

    def test_schedule_signature_ignores_timing_not_work(self):
        a=dict(trace=[dict(kind="mixed",rows=25,decode_rows=24,prefill_tokens=128,executor_ms=300)])
        b=dict(trace=[dict(a["trace"][0],executor_ms=80)])
        self.assertEqual(schedule_signature(a),schedule_signature(b))
        b["trace"][0]["prefill_tokens"]=64
        self.assertNotEqual(schedule_signature(a),schedule_signature(b))


@unittest.skipUnless(importlib.util.find_spec("torch"),"PyTorch required")
class Metadata(unittest.TestCase):
    def test_packed_metadata_same_rows_and_slots(self):
        import torch
        from isocline_infer.engine.packed_metadata import build_packed_batch
        items=fixture()
        with patch.dict("os.environ",FLAGS):
            plain,n=build_packed_batch(Cache(),items,"cpu")
            mixed,m=build_packed_batch(Cache(),items,"cpu",allow_mixed_block_table=True)
        self.assertIsNone(plain.mixed_block_decode_metadata)
        self.assertIsNone(mixed.block_decode_metadata)
        self.assertIsNone(mixed.packed_graph_metadata)
        meta=mixed.mixed_block_decode_metadata
        self.assertEqual(meta.table.shape,(24,16))
        self.assertEqual(meta.lengths.tolist(),[i.state.length+1 for i in items[:24]])
        self.assertEqual(m-n,24*17)
        for k in ("input_ids","positions","write_slots","last_indices"):
            self.assertTrue(torch.equal(getattr(plain,k),getattr(mixed,k)))
        for a,b in zip(plain.segments,mixed.segments):
            self.assertEqual((a.request_id,a.start,a.end,a.past_length),(b.request_id,b.start,b.end,b.past_length))
            self.assertTrue(torch.equal(a.read_slots,b.read_slots))


@unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("triton"),
                     "PyTorch and Triton required")
class GPU(unittest.TestCase):
    def test_full_mixed_attention_preserves_prefill_and_kv_writes(self):
        import torch
        from isocline_infer.engine.packed_metadata import build_packed_batch
        from isocline_infer.models.attention import Attention
        from isocline_infer.models.paged_attention import prepare_decode_batch
        from isocline_infer.memory.paged_cache import PagedKVCache
        if not torch.cuda.is_available() or torch.cuda.get_device_capability(0)!=(8,6):
            self.skipTest("SM86 required")
        settings=dict(FLAGS,ISOCLINE_INFER_BATCH_PREFILL="off",
                      ISOCLINE_INFER_PREFILL_ATTENTION="reference",ISOCLINE_INFER_ATTENTION_PRECISION="legacy")
        with torch.inference_mode(),patch.dict("os.environ",settings):
            torch.manual_seed(337)
            cfg=SimpleNamespace(num_hidden_layers=1,num_key_value_heads=2,head_dim=64)
            cache=PagedKVCache(cfg,num_blocks=1024,block_size=16,device="cuda",dtype=torch.float16)
            cache.keys.normal_(0,.25);cache.values.normal_(0,.25)
            module=Attention().to(device="cuda",dtype=torch.float16).eval()
            items=fixture()
            plain,_=build_packed_batch(Cache(),items,"cuda")
            mixed,_=build_packed_batch(Cache(),items,"cuda",allow_mixed_block_table=True)
            self.assertIsNone(prepare_decode_batch(mixed))
            x=torch.randn(1,plain.num_tokens,896,device="cuda",dtype=torch.float16)*.25
            ref=module.forward_batch(x,cache,0,plain)
            keys=cache.keys.clone();values=cache.values.clone()
            got=module.forward_batch(x,cache,0,mixed)
            self.assertTrue(bool(torch.isfinite(got).all()))
            self.assertEqual(got.shape,ref.shape)
            self.assertTrue(torch.equal(cache.keys,keys))
            self.assertTrue(torch.equal(cache.values,values))
            self.assertTrue(torch.equal(got[:,24:],ref[:,24:]))
            a,b=got[:,:24].float(),ref[:,:24].float()
            rel=((a-b).square().mean()/b.square().mean().clamp_min(1e-12)).sqrt()
            self.assertLess(rel.item(),.01)
