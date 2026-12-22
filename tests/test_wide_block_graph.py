import importlib.util
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from benchmarks.run_linux_wide_graph import validate_widths,greedy_comparison,scaling_gate
from isocline_infer.models.block_table_decode import (
    supported_geometry,block_graph_key,BlockTableDecode,WIDE_FLAG)
from isocline_infer.engine.packed_metadata import plan_compact
from test_compact_decode_metadata import fixture
from test_packed_batch_metadata_host import Cache


class Host(unittest.TestCase):
    def test_explicit_bounded_policy(self):
        for flag in ("0","1"):
            with patch.dict("os.environ",{WIDE_FLAG:flag}):
                for b in (384,512):
                    for c in (128,256):
                        expected=flag=="1"
                        self.assertEqual(supported_geometry(b,c,16),expected)
                        p=plan_compact(Cache(),fixture(b,c-1),allow_block_table=True)
                        # At 384x128 and 512x128 the ordinary dense compact
                        # limit also admits plans, but the direct flag is off.
                        if expected or b*c<=65536:
                            self.assertIsNotNone(p)
                        else:
                            self.assertIsNone(p)
                        meta=BlockTableDecode(SimpleNamespace(shape=(b,c//16)),
                                              SimpleNamespace(shape=(b,)))
                        batch=SimpleNamespace(num_tokens=b,block_decode_metadata=meta,
                            segments=[SimpleNamespace(start=i,query_length=1,past_length=c-1,
                                read_slots=SimpleNamespace(numel=lambda:c)) for i in range(b)])
                        self.assertEqual(block_graph_key(batch),(b,c) if expected else None)
                self.assertFalse(supported_geometry(512,257,16))
                self.assertFalse(supported_geometry(768,128,16))
                self.assertFalse(supported_geometry(384,128,32))
                self.assertTrue(supported_geometry(256,512,16))

    def test_cases(self):
        self.assertEqual(validate_widths([512,256,384],[256,128]),
                         ((256,384,512),(256,128)))
        for r,c in (([512],[128]),([256,512,512],[128]),([256],[512]),
                    ([256,768],[128]),([256],[128,128])):
            self.assertRaises(ValueError,validate_widths,r,c)

    def test_replica_comparison(self):
        ref=[[0,1,2,0],[4,5,6,4]]
        cand=[[0,1,2,0,1,2],[4,5,6,4,5,6]]
        self.assertEqual(greedy_comparison(ref,cand,3)["mismatches"],0)
        cand[1][5]=100
        d=greedy_comparison(ref,cand,3)
        self.assertEqual(d["mismatches"],1)
        self.assertEqual(d["details"][0]["source"],2)

    def test_scaling_gate(self):
        def s(tps,*,good=True,mismatches=0):
            return dict(status="ok",same_width_parity=True,
                        arms={"graph":dict(executor_output_tps=tps)},
                        vs_256=dict(greedy=dict(mismatches=mismatches),
                                    probe=dict(diagnostic_gate=good)))
        ref=[s(100),s(102)]
        self.assertTrue(scaling_gate(ref,[s(120),s(122)])["qualified"])
        self.assertFalse(scaling_gate(ref,[s(120),s(122,mismatches=1)])["qualified"])
        self.assertFalse(scaling_gate(ref,[s(120),s(122,good=False)])["qualified"])
        self.assertFalse(scaling_gate(ref,[s(120),s(105)])["qualified"])
        self.assertFalse(scaling_gate(ref,[s(120),s(170)])["qualified"])
        self.assertFalse(scaling_gate(ref,[s(120),dict(status="skipped_memory_budget")])["qualified"])


@unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("triton"),
                     "PyTorch and Triton required")
class GPU(unittest.TestCase):
    def test_wide_graph_refresh(self):
        import torch
        from isocline_infer.engine.batched_graph import BatchedDecodeGraphs
        from isocline_infer.engine.packed_metadata import build_compact_batch
        from isocline_infer.memory.paged_cache import PagedKVCache
        from isocline_infer.models.native_decode import decode_attention
        from isocline_infer.kernels.block_table_gqa import block_table_gqa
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
        flags[WIDE_FLAG]="1"
        with torch.inference_mode(),patch.dict("os.environ",flags):
            torch.manual_seed(88)
            cfg=SimpleNamespace(num_hidden_layers=1,num_key_value_heads=2,head_dim=64)
            cache=PagedKVCache(cfg,num_blocks=8192,block_size=16,device="cuda",dtype=torch.float16)
            cache.keys.normal_(0,.25);cache.values.normal_(0,.25)
            for b in (384,512):
                q=torch.randn(1,14,b,64,device="cuda",dtype=torch.float16)
                def forward(batch,cache,decode_metadata):
                    x=q+(batch.positions[None,None,:,None]%7).to(q.dtype)*.01
                    x=x+(batch.input_ids[:,None,:,None]%11).to(q.dtype)*.01
                    return decode_attention(x,cache,0,decode_metadata).transpose(1,2).reshape(b,-1)
                registry=BatchedDecodeGraphs(SimpleNamespace(forward_batch=forward),cache,
                                             torch.device("cuda"))
                saved=None;frozen=None
                for i,width in enumerate((113,127,128)):
                    items=fixture(b,width-1,seed=51+i)
                    batch,_=build_compact_batch(Cache(),items,"cuda",allow_block_table=True)
                    self.assertIsNotNone(batch.block_decode_metadata)
                    expected=forward(batch,cache,batch.block_decode_metadata)
                    out=registry.try_forward(batch)
                    self.assertTrue(torch.equal(out,expected))
                    if saved is None:
                        saved=out;frozen=out.clone()
                    self.assertTrue(torch.equal(saved,frozen))
                s=registry.stats()
                self.assertEqual(s["captures"],1)
                self.assertEqual(s["block_table_graph_replays"],3)
                self.assertEqual(s["block_table_graph_updates"],2)
                with patch.dict("os.environ",{WIDE_FLAG:"0"}):
                    m=batch.block_decode_metadata
                    with self.assertRaises(ValueError):
                        block_table_gqa(q,cache.keys[0],cache.values[0],m.table,m.lengths)
                del registry,saved,frozen,out,expected
                torch.cuda.empty_cache()
