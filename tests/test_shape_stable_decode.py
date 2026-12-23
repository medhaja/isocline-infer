import importlib.util
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from benchmarks.run_linux_dynamic_scheduler import SHAPE_PROFILES,profile_settings
from isocline_infer.models.exact_fallback_graph import FLAG,capacity,ExactFallbackAdmission
from isocline_infer.models.block_table_decode import (
    RAGGED_FLAG,DYNAMIC_FLAG,COVERAGE_FLAG,BlockTableDecode,dynamic_graph_bucket,block_graph_key)
from isocline_infer.models.prefill_rope import DECODE_FLAG,decode_mode_for
from test_dynamic_block_graph import items_for,host_batch
from test_packed_batch_metadata_host import Cache


class Host(unittest.TestCase):
    def test_auxiliary_admission_bounded_and_frozen(self):
        a=ExactFallbackAdmission(1)
        k=(20,256,True,"block","exact_fallback")
        j=(36,256,True,"block","exact_fallback")
        self.assertFalse(a.admit(k))
        self.assertTrue(a.admit(k))
        a.entries[k]=object()
        self.assertTrue(a.admit(k))
        self.assertFalse(a.admit(j))
        a.frozen=True
        self.assertTrue(a.admit(k))
        b=ExactFallbackAdmission(1)
        self.assertFalse(b.admit(j))
        b.frozen=True
        self.assertFalse(b.admit(j))
        with patch.dict("os.environ",{FLAG:"5"}):
            with self.assertRaises(ValueError):capacity()
        with patch.dict("os.environ",{FLAG:"2"}):
            self.assertEqual(capacity(),2)

    def test_only_exact_rejected_geometry(self):
        with patch.dict("os.environ",{RAGGED_FLAG:"1",DYNAMIC_FLAG:"1",COVERAGE_FLAG:"off"}):
            for n in range(16,257):
                b=host_batch(n)
                self.assertEqual(block_graph_key(b),(n,256))
                if dynamic_graph_bucket(n) is None:
                    self.assertIsNone(block_graph_key(b,dynamic=True))
            self.assertIsNone(block_graph_key(host_batch(12)))
            self.assertEqual(block_graph_key(host_batch(20)),(20,256))
            self.assertIsNone(block_graph_key(host_batch(20),dynamic=True))

    def test_decode_rope_only_trusted_ragged_metadata(self):
        b=host_batch(20)
        meta=b.block_decode_metadata
        with patch.dict("os.environ",{DECODE_FLAG:"off"}):
            self.assertEqual(decode_mode_for(b,meta),"off")
        with patch.dict("os.environ",{DECODE_FLAG:"fused"}):
            self.assertEqual(decode_mode_for(b,meta),"fused")
            self.assertEqual(decode_mode_for(b,None),"off")
            self.assertEqual(decode_mode_for(b,BlockTableDecode(meta.table,meta.lengths)),"off")
            b.mixed_prefill_metadata=object()
            self.assertEqual(decode_mode_for(b,meta),"off")

    def test_fixed_prefill_schedule(self):
        for p in SHAPE_PROFILES:
            self.assertEqual(profile_settings(64,p),(2048,512,True))
            self.assertEqual(profile_settings(128,p),(2048,128,True))


@unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("triton"),
                     "PyTorch and Triton required")
class GPU(unittest.TestCase):
    def test_same_shape_auxiliary_and_rotary_graphs_full_logits_and_kv(self):
        import torch
        from isocline_infer.config import ModelConfig
        from isocline_infer.models.qwen import QwenForCausalLM
        from isocline_infer.engine.batched_graph import BatchedDecodeGraphs
        from isocline_infer.engine.packed_metadata import build_ragged_direct
        from isocline_infer.memory.paged_cache import PagedKVCache
        from isocline_infer.models.prefill_rope import FLAG as PREFILL_ROPE_FLAG
        if not torch.cuda.is_available() or torch.cuda.get_device_capability(0)!=(8,6):
            self.skipTest("SM86 required")
        flags={RAGGED_FLAG:"1",DYNAMIC_FLAG:"1",COVERAGE_FLAG:"off",FLAG:"1",
            "ISOCLINE_INFER_HIGH_CONCURRENCY_GRAPH":"1","ISOCLINE_INFER_REUSE_GRAPH_METADATA":"1",
            "ISOCLINE_INFER_BLOCK_TABLE_GQA":"1","ISOCLINE_INFER_BLOCK_TABLE_GQA_GRAPH":"1",
            "ISOCLINE_INFER_PADDED_GRAPH":"0","ISOCLINE_INFER_FUSED_GRAPH_METADATA":"0",
            "ISOCLINE_INFER_MAX_DECODE_GRAPHS":"1","ISOCLINE_INFER_ATTENTION_PRECISION":"legacy",
            "ISOCLINE_INFER_PACKED_QKV":"0","ISOCLINE_INFER_EXPERIMENTAL_DYNAMIC_EAGER_FALLBACK":"1",
            PREFILL_ROPE_FLAG:"off",DECODE_FLAG:"off"}
        with torch.inference_mode(),patch.dict("os.environ",flags):
            torch.manual_seed(918)
            cfg=ModelConfig(vocab_size=512,num_hidden_layers=2,intermediate_size=512)
            model=QwenForCausalLM(cfg).to("cuda",dtype=torch.float16).eval()
            cache=PagedKVCache(cfg,num_blocks=1024,block_size=16,device="cuda",dtype=torch.float16)
            registry=BatchedDecodeGraphs(model,cache,"cuda")
            cache.keys.normal_(0,.125);cache.values.normal_(0,.125)
            # Capture fused decode, but use the old RoPE implementation as
            # the exact same-geometry eager control for each changing input.
            for step, n in enumerate((32,20,20,24,20,36,24)):
                order=list(range(n)) if step%2==0 else list(reversed(range(n)))
                batch,_=build_ragged_direct(Cache(),items_for(order,step),"cuda")
                if dynamic_graph_bucket(n) is not None:
                    e=registry._new_block_entry(batch,dynamic_graph_bucket(n))
                else:
                    e=registry._new_block_entry(batch)
                with patch.dict("os.environ",{DECODE_FLAG:"off"}):
                    ref=registry._forward(e)[:n].clone()
                keys=cache.keys[:,:cache.num_blocks].clone()
                values=cache.values[:,:cache.num_blocks].clone()
                with patch.dict("os.environ",{DECODE_FLAG:"fused"}):
                    out=registry.try_forward(batch)
                if step in (1,5):
                    self.assertIsNone(out)
                else:
                    self.assertIsNotNone(out)
                    self.assertTrue(torch.equal(out,ref),f"Logits differ at step {step}")
                    self.assertTrue(torch.equal(keys,cache.keys[:,:cache.num_blocks]))
                    self.assertTrue(torch.equal(values,cache.values[:,:cache.num_blocks]))
                self.assertIsNone(batch.prefill_rope)
            stats=registry.stats()
            self.assertEqual(stats["registry_size"],1)
            self.assertEqual(stats["exact_fallback_keys"],["20x256:block:exact_fallback"])
            self.assertEqual(stats["exact_fallback_replays"],2)
            self.assertEqual(stats["captures"],2)
            self.assertEqual(stats["replays"],5)
            self.assertEqual(stats["fallbacks"],2)
            self.assertEqual(cache.allocator.num_free,cache.num_blocks)
            self.assertGreater(model.model._decode_rope_batches,0)
            self.assertEqual(sum(l.self_attn._decode_fused_rope_calls for l in model.model.layers),
                             2*model.model._decode_rope_batches)
