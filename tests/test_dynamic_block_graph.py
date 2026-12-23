import importlib.util
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from isocline_infer.models.block_table_decode import (
    BlockTableDecode,RAGGED_FLAG,DYNAMIC_FLAG,DYNAMIC_SCRATCH_BLOCKS,
    dynamic_graph_bucket,ragged_bucket,block_graph_key)
from isocline_infer.engine.packed_metadata import plan_ragged_direct
from benchmarks.run_linux_dynamic_block_graph import (
    active_order,greedy_comparison,graph_proof,memory_budget)
from test_packed_batch_metadata_host import State,Cache

FLAGS={RAGGED_FLAG:"1",DYNAMIC_FLAG:"1"}


def items_for(order,step=0):
    result=[]
    for i in order:
        length=180+i%32*2+step
        blocks=list(range(i*16,i*16+(length+15)//16))
        result.append(SimpleNamespace(state=State(str(i),length-1,blocks),
                      token_ids=[i+step+1],is_decode=True))
    return result


def host_batch(n):
    lengths=[180+i%32*2 for i in range(n)]
    segments=[SimpleNamespace(start=i,past_length=l-1,query_length=1,
                    read_slots=SimpleNamespace(numel=lambda l=l:l)) for i,l in enumerate(lengths)]
    return SimpleNamespace(num_tokens=n,segments=segments,
        block_decode_metadata=BlockTableDecode(SimpleNamespace(shape=(n,16)),
                                               SimpleNamespace(shape=(n,)),ragged=True))


class Host(unittest.TestCase):
    def test_policy(self):
        for flags in ({RAGGED_FLAG:"0",DYNAMIC_FLAG:"1"},
                      {RAGGED_FLAG:"1",DYNAMIC_FLAG:"0"}):
            with patch.dict("os.environ",flags):
                self.assertIsNone(dynamic_graph_bucket(27))
                self.assertIsNone(ragged_bucket(27,[200]*27,16))
        with patch.dict("os.environ",FLAGS):
            for n,size in ((16,16),(17,None),(21,None),(22,32),(27,32),(32,32),
                           (43,64),(86,128),(171,256),(255,256),(256,256),(257,None)):
                self.assertEqual(dynamic_graph_bucket(n),size)
            self.assertEqual(ragged_bucket(17,[210]*17,16),256)
            self.assertIsNone(ragged_bucket(15,[210]*15,16))
            self.assertIsNone(block_graph_key(host_batch(17),dynamic=True))
            self.assertEqual(block_graph_key(host_batch(27),dynamic=True),(32,256))
            self.assertEqual(block_graph_key(host_batch(27)),(27,256))

    def test_planner_and_trace(self):
        with patch.dict("os.environ",FLAGS):
            for b in (32,64,128,256):
                active=set()
                for step in range(15):
                    order=active_order(b,step)
                    self.assertEqual(len(order),len(set(order)))
                    self.assertEqual(dynamic_graph_bucket(len(order)),b)
                    active.update(order)
                    if b==32:
                        plan=plan_ragged_direct(Cache(),items_for(order,step))
                        self.assertEqual(plan[-2],256)
                        self.assertEqual(plan[3],list(range(len(order))))
                self.assertEqual(active,set(range(b)))

    def test_graph_proof_memory_and_comparison(self):
        b,c,steps=32,256,14
        counts=[len(active_order(b,s)) for s in range(steps+1)]
        stats=dict(dynamic_block_graph_enabled=True,captures=2,replays=15,
                   greedy_replays=14,block_table_graph_replays=15,block_table_graph_updates=13,
                   padding_rows=sum(b-n for n in counts),real_rows=sum(counts),
                   padded_replays=sum(n!=b for n in counts),dynamic_scratch_rows=DYNAMIC_SCRATCH_BLOCKS,
                   scratch_slots=DYNAMIC_SCRATCH_BLOCKS*16,
                   keys=["32x256:dynamic:block","32x256:greedy:dynamic:block"])
        self.assertTrue(graph_proof(stats,b,c,steps))
        stats["padding_rows"]+=1
        self.assertFalse(graph_proof(stats,b,c,steps))
        mem=memory_budget(256,256,6*2**30,True)
        self.assertEqual(mem["estimated_pool_peak_mib"],2*mem["pool_mib"]+24)
        self.assertTrue(mem["admitted"])
        self.assertFalse(memory_budget(256,256,2*2**30,True)["admitted"])
        a=[dict(order=[2,0],tokens=[10,20])]
        z=[dict(order=[2,0],tokens=[10,21])]
        self.assertEqual(greedy_comparison(a,z)["details"][0]["row"],0)
        self.assertRaises(ValueError,greedy_comparison,a,[dict(order=[0,2],tokens=[10,20])])


@unittest.skipUnless(importlib.util.find_spec("torch"),"PyTorch required")
class TensorMetadata(unittest.TestCase):
    def test_static_padding_refresh_cpu(self):
        import torch
        from isocline_infer.engine.batch import PackedBatch
        from isocline_infer.engine.batched_graph import GraphEntry,update_dynamic_block_graph_metadata
        from isocline_infer.engine.packed_metadata import build_ragged_direct
        scratch=torch.arange(1024,1056)*16
        static=PackedBatch(torch.empty((1,32),dtype=torch.long),torch.empty(32,dtype=torch.long),
                           torch.empty(32,dtype=torch.long),torch.arange(32),[])
        entry=GraphEntry(static,None,None,block_metadata=BlockTableDecode(
            torch.empty((32,16),dtype=torch.long),torch.empty(32,dtype=torch.long),ragged=True))
        pointers=(entry.block_metadata.table.data_ptr(),entry.batch.write_slots.data_ptr())
        with patch.dict("os.environ",FLAGS):
            for step in (1,2,3,0):
                order=active_order(32,step);n=len(order)
                batch,_=build_ragged_direct(Cache(),items_for(order,step),"cpu")
                update_dynamic_block_graph_metadata(entry,batch,scratch,scratch//16)
                for f in ("positions","write_slots","last_indices"):
                    self.assertTrue(torch.equal(getattr(static,f)[:n],getattr(batch,f)))
                self.assertTrue(torch.equal(static.input_ids[:,:n],batch.input_ids))
                self.assertTrue(torch.equal(entry.block_metadata.table[:n],batch.block_decode_metadata.table))
                self.assertTrue(torch.equal(entry.block_metadata.lengths[:n],batch.block_decode_metadata.lengths))
                self.assertTrue(torch.equal(static.write_slots[n:],scratch[:32-n]))
                self.assertTrue(torch.equal(entry.block_metadata.table[n:,0],scratch[:32-n]//16))
                self.assertTrue(bool((entry.block_metadata.table[n:,1:]==-1).all()))
                self.assertTrue(bool((entry.block_metadata.lengths[n:]==1).all()))
                self.assertEqual(pointers,(entry.block_metadata.table.data_ptr(),static.write_slots.data_ptr()))


@unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("triton"),
                     "PyTorch and Triton required")
class GPU(unittest.TestCase):
    def test_dynamic_graph_reuse_and_physical_scratch_isolation(self):
        import torch
        from isocline_infer.engine.batched_graph import BatchedDecodeGraphs
        from isocline_infer.engine.packed_metadata import build_ragged_direct
        from isocline_infer.memory.paged_cache import PagedKVCache
        from isocline_infer.models.native_decode import decode_attention
        if not torch.cuda.is_available() or torch.cuda.get_device_capability(0)!=(8,6):
            self.skipTest("SM86 required")
        flags=dict(FLAGS,ISOCLINE_INFER_HIGH_CONCURRENCY_GRAPH="1",
                   ISOCLINE_INFER_REUSE_GRAPH_METADATA="1",
                   ISOCLINE_INFER_BLOCK_TABLE_GQA="1",ISOCLINE_INFER_BLOCK_TABLE_GQA_GRAPH="1",
                   ISOCLINE_INFER_PADDED_GRAPH="0",ISOCLINE_INFER_FUSED_GRAPH_METADATA="0",
                   ISOCLINE_INFER_MAX_DECODE_GRAPHS="4",ISOCLINE_INFER_ATTENTION_PRECISION="legacy",
                   ISOCLINE_INFER_EXPERIMENTAL_DYNAMIC_EAGER_FALLBACK="1")
        with torch.inference_mode(),patch.dict("os.environ",flags):
            torch.manual_seed(76)
            cfg=SimpleNamespace(num_hidden_layers=1,num_key_value_heads=2,head_dim=64)
            cache=PagedKVCache(cfg,num_blocks=1024,block_size=16,device="cuda",dtype=torch.float16)
            base=torch.randn(1,14,1,64,device="cuda",dtype=torch.float16)
            def forward(batch,cache,decode_metadata):
                x=base+(batch.input_ids[:,None,:,None]%11).to(base.dtype)*.01
                x=x+(batch.positions[None,None,:,None]%7).to(base.dtype)*.01
                cache.write(0,batch.write_slots,x[:,:2],x[:,2:4])
                return decode_attention(x,cache,0,decode_metadata).transpose(1,2).reshape(batch.num_tokens,-1)
            registry=BatchedDecodeGraphs(SimpleNamespace(forward_batch=forward),cache,"cuda")
            self.assertEqual(cache.keys.shape[1],cache.num_blocks+DYNAMIC_SCRATCH_BLOCKS)
            self.assertEqual(cache.allocator.num_free,cache.num_blocks)
            cache.keys.normal_(0,.25);cache.values.normal_(0,.25)
            frozen=saved=None
            for greedy in (False,True):
                for step in (0,1,2,3,0):
                    order=active_order(32,step)
                    batch,_=build_ragged_direct(Cache(),items_for(order,step),"cuda")
                    expected=forward(batch,cache,batch.block_decode_metadata)
                    if greedy:
                        expected=expected.argmax(-1)
                    keys=cache.keys[:,:cache.num_blocks].clone()
                    values=cache.values[:,:cache.num_blocks].clone()
                    out=registry.try_forward(batch,greedy=greedy)
                    self.assertTrue(torch.equal(out,expected))
                    self.assertTrue(torch.equal(keys,cache.keys[:,:cache.num_blocks]))
                    self.assertTrue(torch.equal(values,cache.values[:,:cache.num_blocks]))
                    if saved is None:
                        saved=out;frozen=out.clone()
                    self.assertTrue(torch.equal(saved,frozen))
            stats=registry.stats()
            self.assertEqual(stats["captures"],2)
            self.assertEqual(stats["block_table_graph_updates"],8)
            self.assertEqual(stats["padded_replays"],6)
            self.assertEqual(stats["padding_rows"],2*(1+4+8))
            self.assertEqual(set(stats["keys"]),{"32x256:dynamic:block","32x256:greedy:dynamic:block"})
            self.assertEqual(cache.allocator.num_free,cache.num_blocks)
            # 17 rows require too much padding; caller retains direct eager.
            batch,_=build_ragged_direct(Cache(),items_for(range(17)),"cuda")
            self.assertIsNone(registry.try_forward(batch,greedy=True))
            self.assertEqual(registry.stats()["fallback_reasons"]["block_graph_ineligible"],1)
            # Compare graph and registry-full fallback on identical bucket
            # shape, then check that no captured entry or dummy output escapes.
            order=active_order(32,3)
            batch,_=build_ragged_direct(Cache(),items_for(order,3),"cuda")
            expected_full=registry.try_forward(batch,greedy=False)
            expected_greedy=registry.try_forward(batch,greedy=True)
            keys=cache.keys[:,:cache.num_blocks].clone()
            values=cache.values[:,:cache.num_blocks].clone()
            torch.cuda.synchronize()
            registry.entries.clear()
            registry.max_graphs=0
            for greedy,expected in ((False,expected_full),(True,expected_greedy)):
                actual=registry.try_forward(batch,greedy=greedy)
                self.assertTrue(torch.equal(expected,actual))
                self.assertTrue(torch.equal(keys,cache.keys[:,:cache.num_blocks]))
                self.assertTrue(torch.equal(values,cache.values[:,:cache.num_blocks]))
            stats=registry.stats()
            self.assertEqual(stats["dynamic_eager_fallbacks"],2)
            self.assertEqual(stats["dynamic_eager_real_rows"],2*len(order))
            self.assertEqual(stats["dynamic_eager_padding_rows"],2*(32-len(order)))
            self.assertEqual(stats["registry_size"],0)
            self.assertEqual(stats["captures"],2)
            registry.dynamic_eager_fallback=False
            self.assertIsNone(registry.try_forward(batch,greedy=True))

