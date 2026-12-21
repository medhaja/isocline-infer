import importlib.util
import unittest
from unittest.mock import patch

from isocline_infer.engine.packed_metadata import plan_compact
from isocline_infer.models.block_table_decode import supported_geometry
from test_compact_decode_metadata import fixture
from test_packed_batch_metadata_host import Cache
from benchmarks.run_linux_direct_block_ablation import parse_cases, qualify


class DirectBlockHost(unittest.TestCase):
    def test_policy_and_bounded_extension(self):
        for batch,width in ((64,256),(128,512),(256,512),(256,500)):
            self.assertTrue(supported_geometry(batch,width,16))
            self.assertIsNotNone(plan_compact(Cache(),fixture(batch,width-1),allow_block_table=True))
        self.assertIsNone(plan_compact(Cache(),fixture(256,511)))
        for batch,width,bs in ((32,512,16),(129,512,16),(64,513,16),(64,256,32),(64,1,16)):
            self.assertFalse(supported_geometry(batch,width,bs))
        self.assertIsNone(plan_compact(Cache(),fixture(256,512),allow_block_table=True))

    def test_mixed_and_prefill_reject(self):
        items=fixture(64,255)
        items[2].is_decode=False
        self.assertIsNone(plan_compact(Cache(),items,allow_block_table=True))
        items[2].is_decode=True
        items[3].state.length-=1
        self.assertIsNone(plan_compact(Cache(),items,allow_block_table=True))

    def test_report_gates(self):
        self.assertEqual(parse_cases(["256:512"]),((256,512),))
        with self.assertRaises(ValueError):
            parse_cases(["32:256"])
        def r(speed,good=True,mismatches=0):
            return dict(status="ok",quality=dict(diagnostic_gate=good),
                        greedy_mismatches=mismatches,speedup=speed)
        self.assertTrue(qualify([r(2),r(2.1)])["speed_qualified"])
        self.assertFalse(qualify([r(2),r(2.1,False)])["speed_qualified"])
        self.assertFalse(qualify([r(2),r(2.1,mismatches=1)])["correctness_qualified"])
        self.assertFalse(qualify([r(2),r(1.1)])["speed_qualified"])
        self.assertFalse(qualify([r(2)])["correctness_qualified"])


@unittest.skipUnless(importlib.util.find_spec("torch"),"PyTorch unavailable")
class DirectBlockGPU(unittest.TestCase):
    def test_metadata_and_native_dispatch(self):
        import torch
        from isocline_infer.engine.packed_metadata import build_compact_batch
        from isocline_infer.models.native_decode import decode_attention
        from isocline_infer.memory.paged_cache import PagedKVCache
        from types import SimpleNamespace
        if not torch.cuda.is_available() or torch.cuda.get_device_capability(0)!=(8,6):
            self.skipTest("SM86 required")
        with torch.inference_mode(),patch.dict("os.environ",{"ISOCLINE_INFER_ATTENTION_PRECISION":"legacy"}):
            cfg=SimpleNamespace(num_hidden_layers=1,num_key_value_heads=2,head_dim=64)
            cache=PagedKVCache(cfg,num_blocks=8192,block_size=16,device="cuda",dtype=torch.float16)
            cache.keys.normal_(0,.25)
            cache.values.normal_(0,.25)
            items=fixture(64,254)
            batch,_=build_compact_batch(Cache(),items,"cuda",allow_block_table=True)
            meta=batch.block_decode_metadata
            self.assertTrue(torch.equal(meta.table.cpu(),torch.tensor([i.state.block_table for i in items])))
            self.assertEqual(meta.lengths.cpu().tolist(),[255]*64)
            q=torch.randn(1,14,64,64,device="cuda",dtype=torch.float16)
            from isocline_infer.models.paged_attention import vectorized_decode_attention,prepare_decode_batch
            ref=vectorized_decode_attention(q,cache,0,prepare_decode_batch(batch))
            out=decode_attention(q,cache,0,meta)
            torch.testing.assert_close(out,ref,atol=0.001,rtol=0.01)
            batch,_=build_compact_batch(Cache(),items,"cuda")
            self.assertIsNone(batch.block_decode_metadata)


if __name__=="__main__":
    unittest.main()
