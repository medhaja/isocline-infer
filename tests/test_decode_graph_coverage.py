import importlib.util
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from benchmarks.run_linux_dynamic_scheduler import COVERAGE_PROFILES,profile_settings
from isocline_infer.models.block_table_decode import (
    COVERAGE_FLAG,RAGGED_FLAG,DYNAMIC_FLAG,DYNAMIC_SCRATCH_BLOCKS,
    dynamic_graph_bucket,ragged_bucket,block_graph_key)
from isocline_infer.engine.packed_metadata import plan_ragged_direct,plan_mixed_direct
from test_dynamic_block_graph import items_for,host_batch
from test_mixed_block_attention import fixture
from test_packed_batch_metadata_host import Cache

FLAGS={RAGGED_FLAG:"1",DYNAMIC_FLAG:"1",COVERAGE_FLAG:"complete",
       "ISOCLINE_INFER_EXPERIMENTAL_MIXED_BLOCK_GQA":"1"}


class Host(unittest.TestCase):
    def test_complete_covers_every_row_count_within_scratch(self):
        with patch.dict("os.environ",FLAGS):
            for n in range(1,257):
                size=dynamic_graph_bucket(n)
                self.assertEqual(size,1<<(n-1).bit_length())
                self.assertLessEqual(size,2*n)
                self.assertLessEqual(size-n,DYNAMIC_SCRATCH_BLOCKS)
                self.assertEqual(ragged_bucket(n,[200]*n,16),256)
                self.assertEqual(block_graph_key(host_batch(n),dynamic=True),(size,256))
            for n in (0,257):
                self.assertIsNone(dynamic_graph_bucket(n))
            self.assertIsNone(ragged_bucket(1,[513],16))
            self.assertIsNone(ragged_bucket(1,[1],16))
            self.assertIsNone(ragged_bucket(1,[200],8))

    def test_relaxed_and_default_policies(self):
        with patch.dict("os.environ",{**FLAGS,COVERAGE_FLAG:"relaxed"}):
            for n in range(16,257):
                self.assertEqual(dynamic_graph_bucket(n),1<<(n-1).bit_length())
            self.assertIsNone(dynamic_graph_bucket(12))
            self.assertIsNone(ragged_bucket(12,[200]*12,16))
        with patch.dict("os.environ",{**FLAGS,COVERAGE_FLAG:"off"}):
            self.assertIsNone(dynamic_graph_bucket(20))
            self.assertIsNone(dynamic_graph_bucket(12))
            self.assertEqual(dynamic_graph_bucket(24),32)
        with patch.dict("os.environ",{**FLAGS,DYNAMIC_FLAG:"0"}):
            self.assertIsNone(dynamic_graph_bucket(12))
            self.assertIsNone(ragged_bucket(12,[200]*12,16))

    def test_small_pure_decode_does_not_change_mixed_policy(self):
        with patch.dict("os.environ",FLAGS):
            for n in (1,3,8,12,15):
                items=items_for(range(n))
                p=plan_ragged_direct(Cache(),items)
                self.assertEqual(len(p[0]),n)
                self.assertEqual(p[-2],256)
                self.assertIsNone(plan_ragged_direct(Cache(),items,coverage=False))
                self.assertIsNone(plan_mixed_direct(Cache(),fixture(n)))
            self.assertEqual(plan_mixed_direct(Cache(),fixture(24))[0],24)
            self.assertIsNone(plan_ragged_direct(Cache(),fixture(24)))

    def test_ablation_uses_identical_schedules(self):
        for p in COVERAGE_PROFILES:
            self.assertEqual(profile_settings(64,p),(2048,512,True))
            self.assertEqual(profile_settings(128,p),(2048,128,True))


@unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("triton"),
                     "PyTorch and Triton required")
class GPU(unittest.TestCase):
    def test_graph_capture_and_refresh_across_all_eight_buckets(self):
        # Shared memory must not let one graph's replay disturb another's.
        for shared in ("0","1"):
            with self.subTest(shared=shared):
                self.capture_and_refresh(shared)

    def capture_and_refresh(self,shared):
        import torch
        from isocline_infer.engine.batched_graph import BatchedDecodeGraphs
        from isocline_infer.engine.packed_metadata import build_ragged_direct
        from isocline_infer.memory.paged_cache import PagedKVCache
        from isocline_infer.models.native_decode import decode_attention
        if not torch.cuda.is_available() or torch.cuda.get_device_capability(0)!=(8,6):
            self.skipTest("SM86 required")
        flags={**FLAGS,"ISOCLINE_INFER_HIGH_CONCURRENCY_GRAPH":"1",
            "ISOCLINE_INFER_REUSE_GRAPH_METADATA":"1","ISOCLINE_INFER_BLOCK_TABLE_GQA":"1",
            "ISOCLINE_INFER_BLOCK_TABLE_GQA_GRAPH":"1","ISOCLINE_INFER_PADDED_GRAPH":"0",
            "ISOCLINE_INFER_FUSED_GRAPH_METADATA":"0","ISOCLINE_INFER_MAX_DECODE_GRAPHS":"8","ISOCLINE_INFER_SHARED_GRAPH_MEMORY":shared,
            "ISOCLINE_INFER_ATTENTION_PRECISION":"legacy",
            "ISOCLINE_INFER_EXPERIMENTAL_DYNAMIC_EAGER_FALLBACK":"1"}
        with torch.inference_mode(),patch.dict("os.environ",flags):
            torch.manual_seed(836)
            cfg=SimpleNamespace(num_hidden_layers=1,num_key_value_heads=2,head_dim=64)
            cache=PagedKVCache(cfg,num_blocks=2048,block_size=16,device="cuda",dtype=torch.float16)
            base=torch.randn((1,14,1,64),device="cuda",dtype=torch.float16)
            def forward(batch,cache,decode_metadata):
                q=base+(batch.input_ids[:,None,:,None]%11).to(base.dtype)*.01
                q=q+(batch.positions[None,None,:,None]%7).to(base.dtype)*.01
                cache.write(0,batch.write_slots,q[:,:2],q[:,2:4])
                return decode_attention(q,cache,0,decode_metadata).transpose(1,2).reshape(batch.num_tokens,-1)
            registry=BatchedDecodeGraphs(SimpleNamespace(forward_batch=forward),cache,"cuda")
            cache.keys.normal_(0,.25);cache.values.normal_(0,.25)
            first=(1,2,3,5,9,20,36,67)
            second=(128,64,32,16,8,4,2,1)
            saved=frozen=None
            for step,n in enumerate(first+second):
                order=list(range(n)) if step<8 else list(reversed(range(n)))
                batch,_=build_ragged_direct(Cache(),items_for(order,step),"cuda")
                # Reference with the same padded GEMM geometry and physical slots.
                entry=registry._new_block_entry(batch,dynamic_graph_bucket(n))
                ref=registry._forward(entry)[:n].clone()
                keys=cache.keys[:,:cache.num_blocks].clone()
                values=cache.values[:,:cache.num_blocks].clone()
                got=registry.try_forward(batch)
                self.assertIsNotNone(got)
                self.assertTrue(torch.equal(got,ref))
                self.assertTrue(torch.equal(cache.keys[:,:cache.num_blocks],keys))
                self.assertTrue(torch.equal(cache.values[:,:cache.num_blocks],values))
                if saved is None:
                    saved=got;frozen=got.clone()
                self.assertTrue(torch.equal(saved,frozen))
            stats=registry.stats()
            self.assertEqual(stats["captures"],8)
            self.assertEqual(stats["block_table_graph_replays"],16)
            self.assertEqual(stats["block_table_graph_updates"],8)
            self.assertEqual(stats["fallbacks"],0)
            self.assertEqual(stats["padding_rows"],sum(dynamic_graph_bucket(n)-n for n in first+second))
            self.assertEqual(cache.allocator.num_free,cache.num_blocks)
