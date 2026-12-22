import importlib.util
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from isocline_infer.models.block_table_decode import BlockTableDecode, block_graph_key
from benchmarks.run_linux_direct_block_ablation import compare_margins, qualify


class DirectGraphHost(unittest.TestCase):
    def test_exact_table_key(self):
        def batch(rows,width):
            segments=[SimpleNamespace(start=i,query_length=1,past_length=width-1,
                      read_slots=SimpleNamespace(numel=lambda:width)) for i in range(rows)]
            meta=BlockTableDecode(SimpleNamespace(shape=(rows,(width+15)//16)),
                                  SimpleNamespace(shape=(rows,)))
            return SimpleNamespace(segments=segments,num_tokens=rows,block_decode_metadata=meta)
        for rows,width,expected in [(64,245,(64,256)),(128,256,(128,256)),
                (256,497,(256,512)),(256,512,(256,512)),(64,257,(64,272))]:
            self.assertEqual(block_graph_key(batch(rows,width)),expected)
        for rows,width in [(32,256),(63,256),(256,513),(64,1)]:
            self.assertIsNone(block_graph_key(batch(rows,width)))
        a=batch(64,245)
        a.segments[0].past_length-=1
        self.assertIsNone(block_graph_key(a))
        a=batch(64,245)
        a.block_decode_metadata=None
        self.assertIsNone(block_graph_key(a))

    def test_exact_graph_qualification(self):
        def r(exact=True,mis=0):
            return dict(status="ok",quality=dict(diagnostic_gate=True,bitwise_exact=exact),
                        greedy_mismatches=mis,speedup=1.2)
        self.assertTrue(qualify([r(),r()],exact=True)["speed_qualified"])
        self.assertFalse(qualify([r(False),r()],exact=True)["correctness_qualified"])
        self.assertFalse(qualify([r(),r(mis=1)],exact=True)["correctness_qualified"])

    def test_margin_counts_replicated_sources(self):
        a=dict(token=3,margin=.01,nll=2.)
        b=dict(token=4,margin=.005,nll=2.001)
        r=compare_margins([[a,a,a,a],[a,a,a,a]],[[b,a,b,a],[a,a,a,a]],2)
        self.assertEqual(r["rows"],8)
        self.assertEqual(r["mismatches"],2)
        self.assertEqual(r["distinct_source_steps"],1)
        self.assertAlmostEqual(r["max_reference_margin_on_mismatch"],.01)
        self.assertAlmostEqual(r["nll_delta"],.00025)
        with self.assertRaises(ValueError):
            compare_margins([[a,a]],[[a]],2)


@unittest.skipUnless(importlib.util.find_spec("torch"),"PyTorch unavailable")
class DirectGraphGPU(unittest.TestCase):
    def test_static_table_update_and_output_ownership(self):
        import torch
        from isocline_infer.engine.batched_graph import BatchedDecodeGraphs
        from isocline_infer.engine.packed_metadata import build_compact_batch
        from isocline_infer.memory.paged_cache import PagedKVCache
        from isocline_infer.models.native_decode import decode_attention
        from test_compact_decode_metadata import fixture
        from test_packed_batch_metadata_host import Cache
        if not torch.cuda.is_available() or torch.cuda.get_device_capability(0)!=(8,6):
            self.skipTest("SM86 required")
        flags=dict(ISOCLINE_INFER_HIGH_CONCURRENCY_GRAPH="1",
                   ISOCLINE_INFER_REUSE_GRAPH_METADATA="1",
                   ISOCLINE_INFER_BLOCK_TABLE_GQA="1",
                   ISOCLINE_INFER_BLOCK_TABLE_GQA_GRAPH="1",
                   ISOCLINE_INFER_PADDED_GRAPH="0",
                   ISOCLINE_INFER_FUSED_GRAPH_METADATA="0",
                   ISOCLINE_INFER_MAX_DECODE_GRAPHS="4",
                   ISOCLINE_INFER_ATTENTION_PRECISION="legacy")
        with torch.inference_mode(),patch.dict("os.environ",flags):
            torch.manual_seed(21)
            cfg=SimpleNamespace(num_hidden_layers=1,num_key_value_heads=2,head_dim=64)
            cache=PagedKVCache(cfg,num_blocks=8192,block_size=16,device="cuda",dtype=torch.float16)
            cache.keys.normal_(0,.25)
            cache.values.normal_(0,.25)
            q=torch.randn(1,14,64,64,device="cuda",dtype=torch.float16)

            def forward(batch,cache,decode_metadata):
                # Position and token changes exercise graph-owned input copies
                # as well as new physical tables and lengths.
                x=q+(batch.positions[None,None,:,None]%7).to(q.dtype)*.01
                x=x+(batch.input_ids[:,None,:,None]%11).to(q.dtype)*.01
                y=decode_attention(x,cache,0,decode_metadata)
                return y.transpose(1,2).reshape(64,-1)

            model=SimpleNamespace(forward_batch=forward)
            registry=BatchedDecodeGraphs(model,cache,torch.device("cuda"))
            self.assertTrue(registry.block_table_graph)
            saved=None
            for greedy in (False,True):
                for i,width in enumerate((241,255)):
                    items=fixture(64,width-1,seed=210+i)
                    for item in items:
                        item.token_ids[0]+=i
                    batch,_=build_compact_batch(Cache(),items,"cuda",allow_block_table=True)
                    expected=forward(batch,cache,batch.block_decode_metadata)
                    if greedy:
                        expected=expected.argmax(-1)
                    out=registry.try_forward(batch,greedy=greedy)
                    self.assertIsNotNone(out)
                    self.assertTrue(torch.equal(out,expected))
                    if saved is None:
                        saved=(out,out.clone())
                    self.assertTrue(torch.equal(*saved))
            stats=registry.stats()
            self.assertEqual(stats["captures"],2)
            self.assertEqual(stats["block_table_graph_replays"],4)
            self.assertEqual(stats["block_table_graph_updates"],2)
            self.assertEqual(stats["scratch_slots"],0)
            self.assertEqual(set(stats["keys"]),{"64x256:block","64x256:greedy:block"})
            registry.max_graphs=2
            batch,_=build_compact_batch(Cache(),fixture(64,256),"cuda",allow_block_table=True)
            self.assertIsNone(registry.try_forward(batch))
            self.assertEqual(registry.stats()["fallback_reasons"]["registry_full"],1)


if __name__=="__main__":
    unittest.main()
