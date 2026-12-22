import importlib.util
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from benchmarks.run_linux_shortlist_graph import fallback_plan,proof,compare_greedy


class Host(unittest.TestCase):
    def test_dynamic_fixed_overflow(self):
        flags=[False]*8+[True]*56
        self.assertEqual(fallback_plan(flags,"dynamic"),
                         dict(uncertain=list(range(8)),full=False,corrected=8,executed_rows=8))
        self.assertEqual(fallback_plan(flags,"fixed"),
                         dict(uncertain=list(range(8)),full=False,corrected=8,executed_rows=16))
        flags=[False]*17+[True]*47
        self.assertEqual(fallback_plan(flags,"fixed"),
                         dict(uncertain=list(range(17)),full=True,corrected=64,executed_rows=80))
        self.assertEqual(fallback_plan([True]*64,"fixed")["executed_rows"],16)

    def test_proof_and_mismatch_attribution(self):
        clear=[False]*2+[True]*62
        event=dict(clear=clear,**fallback_plan(clear,"dynamic"))
        stats=dict(capture_calls=3,events=[event]*2)
        self.assertTrue(proof(stats,"dynamic",64,2))
        self.assertFalse(proof(stats,"dynamic",64,3))
        self.assertFalse(proof(dict(stats,capture_calls=2),"dynamic",64,2))
        ref=[[0]*64,[0]*64]
        got=[[0]*64,[0]*64]
        got[0][0]=4;got[1][2]=3
        result=compare_greedy(ref,dict(greedy=got,shortlist=stats),12)
        self.assertEqual(result["mismatches"],2)
        self.assertEqual(result["clear_mismatches"],1)
        self.assertEqual(result["fallback_rows"],4)
        self.assertEqual(result["rows"],128)


@unittest.skipUnless(importlib.util.find_spec("torch"),"PyTorch required")
class GPU(unittest.TestCase):
    def test_real_registry_replay_and_overflow(self):
        import torch
        from benchmarks.run_linux_shortlist_graph import attach
        from isocline_infer.engine.batched_graph import BatchedDecodeGraphs
        from isocline_infer.engine.packed_metadata import build_compact_batch
        from isocline_infer.memory.paged_cache import PagedKVCache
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
                   ISOCLINE_INFER_MAX_DECODE_GRAPHS="4")
        with torch.inference_mode(),patch.dict("os.environ",flags):
            cfg=SimpleNamespace(num_hidden_layers=1,num_key_value_heads=2,head_dim=64)
            cache=PagedKVCache(cfg,num_blocks=8192,block_size=16,device="cuda",dtype=torch.float16)
            def backbone(batch,cache,decode_metadata):
                return batch.input_ids.to(torch.float16).unsqueeze(-1)-.5
            def head(hidden):
                return torch.cat((hidden,-hidden,torch.zeros_like(hidden)),dim=-1)
            def full(batch,cache,decode_metadata):
                return head(backbone(batch,cache,decode_metadata)[0].index_select(0,batch.last_indices))
            model=SimpleNamespace(model=SimpleNamespace(forward_batch=backbone),lm_head=head,forward_batch=full)
            def screen(hidden):
                ref=head(hidden).argmax(-1)
                clear=hidden[:,0]>0
                ids=torch.where(clear,ref,(ref+1)%3)
                return ids,hidden[:,0],clear
            prepared=SimpleNamespace(torch=torch,model=model,valid=lambda:True,run=screen)
            for profile in ("dynamic","fixed"):
                registry=BatchedDecodeGraphs(model,cache,device=torch.device("cuda"))
                stats=dict(capture_calls=0,events=[])
                orig=registry.try_forward
                with attach(registry,prepared,profile,stats):
                    saved=None
                    for i,count in enumerate((0,8,33,4)):
                        items=fixture(64,241+i)
                        for j,item in enumerate(items):
                            item.token_ids[0]=0 if j<count else 1
                        batch,_=build_compact_batch(Cache(),items,"cuda",allow_block_table=True)
                        expected=full(batch,cache,batch.block_decode_metadata).argmax(-1)
                        result=registry.try_forward(batch,greedy=True)
                        self.assertTrue(torch.equal(result,expected))
                        if saved is None:
                            saved=result,result.clone()
                        self.assertTrue(torch.equal(*saved))
                    self.assertTrue(proof(stats,profile,64,4))
                    self.assertEqual(registry.stats()["captures"],1)
                    self.assertEqual(registry.stats()["block_table_graph_replays"],4)
                self.assertEqual(registry.try_forward,orig)
                self.assertEqual([e["full"] for e in stats["events"]],
                                 [False,False,profile=="fixed",False])
                del registry
