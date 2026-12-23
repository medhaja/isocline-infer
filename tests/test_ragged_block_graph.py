import importlib.util
import random
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from isocline_infer.engine.packed_metadata import plan_ragged_direct,plan_metadata
from isocline_infer.models.block_table_decode import (
    BlockTableDecode,RAGGED_FLAG,ragged_bucket,block_graph_key)
from benchmarks.run_linux_ragged_block_graph import (
    parse_cases,source_contexts,row_order,restore,greedy_comparison,graph_proof,timed_decode)
from test_packed_batch_metadata_host import State,Cache


def fixture(b,width,seed=13):
    rng=random.Random(seed)
    return [SimpleNamespace(
        state=State(str(i),h-1,rng.sample(range(8192),(h+15)//16)),
        token_ids=[i+1],is_decode=True)
        for i,h in enumerate(width//2+j*(width-width//2)//(b-1) for j in range(b))]


class Host(unittest.TestCase):
    def test_timed_decode_calls_executor(self):
        events=[]
        output=object()
        torch=SimpleNamespace(cuda=SimpleNamespace(synchronize=lambda: events.append("sync")))
        batch=object()
        def execute(inputs,*,greedy):
            self.assertIs(inputs,batch)
            self.assertTrue(greedy)
            events.append("execute")
            return output
        executor=SimpleNamespace(execute_batch=execute)
        with patch("benchmarks.run_linux_ragged_block_graph.time.perf_counter",
                   side_effect=[10.0,10.025]):
            actual,elapsed=timed_decode(torch,executor,batch)
        self.assertIs(actual,output)
        self.assertAlmostEqual(elapsed,.025)
        self.assertEqual(events,["sync","execute"])


    def test_opt_in_policy(self):
        for flag in ("0","1"):
            with patch.dict("os.environ",{RAGGED_FLAG:flag}):
                for b in (16,32,64,128,256):
                    lengths=[128+(i%2)*100 for i in range(b)]
                    self.assertEqual(ragged_bucket(b,lengths,16),256 if flag=="1" else None)
                self.assertIsNone(ragged_bucket(17,[128]*17,16))
                self.assertIsNone(ragged_bucket(32,[128]*31,16))
                self.assertIsNone(ragged_bucket(32,[1]*32,16))
                self.assertIsNone(ragged_bucket(32,[513]*32,16))
                self.assertIsNone(ragged_bucket(32,[2]*31+[512],16))
                self.assertIsNone(ragged_bucket(32,[128]*32,32))

    def test_planner_matches_legacy_and_sentinel_tails(self):
        with patch.dict("os.environ",{RAGGED_FLAG:"1"}):
            for b,w in ((16,111),(32,255),(128,501),(256,245)):
                items=fixture(b,w)
                x=plan_ragged_direct(Cache(),items)
                t,p,write,last,table,nb,bucket,lengths=x
                rt,rp,rw,rl,reads,_=plan_metadata(Cache(),items)
                self.assertEqual((t,p,write,last),(rt,rp,rw,rl))
                self.assertEqual(len(table),b*nb)
                actual=[]
                for i,l in enumerate(lengths):
                    row=table[i*nb:(i+1)*nb]
                    n=(l+15)//16
                    self.assertEqual(row[n:],[-1]*(nb-n))
                    self.assertEqual(row[:n],items[i].state.block_table)
                    actual.extend([blk*16+j for blk in row[:n] for j in range(16)][:l])
                self.assertEqual(actual,reads)
                self.assertEqual(nb*16,bucket)
            items=fixture(32,250)
            items[0].is_decode=False
            self.assertIsNone(plan_ragged_direct(Cache(),items))
            items[0].is_decode=True
            items[0].state.block_table.pop()
            self.assertRaises(ValueError,plan_ragged_direct,Cache(),items)

    def test_graph_key_variable_context(self):
        with patch.dict("os.environ",{RAGGED_FLAG:"1"}):
            for b,w,bucket in ((16,111,128),(64,245,256),(256,501,512)):
                lengths=[item.state.length+1 for item in fixture(b,w)]
                segments=[SimpleNamespace(start=i,past_length=l-1,query_length=1,
                          read_slots=SimpleNamespace(numel=lambda l=l:l)) for i,l in enumerate(lengths)]
                meta=BlockTableDecode(SimpleNamespace(shape=(b,bucket//16)),
                        SimpleNamespace(shape=(b,)),ragged=True)
                batch=SimpleNamespace(num_tokens=b,segments=segments,block_decode_metadata=meta)
                self.assertEqual(block_graph_key(batch),(b,bucket))
                with patch.dict("os.environ",{RAGGED_FLAG:"0"}):
                    self.assertIsNone(block_graph_key(batch))
                segments[-1].past_length+=1
                self.assertIsNone(block_graph_key(batch))

    def test_fixture_reorder_and_gate_proof(self):
        self.assertEqual(parse_cases(["32:256","256:512"]),((32,256),(256,512)))
        self.assertRaises(ValueError,parse_cases,["31:256"])
        self.assertEqual(source_contexts(128,3),[64,96,128])
        for i in range(20):
            order=row_order(32,i)
            self.assertEqual(restore([3*j for j in order],order),list(range(0,96,3)))
        ref=[[0,1,2,0],[3,4,5,3]]
        cand=[[0,1,2,0],[3,4,5,7]]
        r=greedy_comparison(ref,cand,3)
        self.assertEqual(r["mismatches"],1)
        self.assertEqual(r["details"][0]["source"],0)
        s=dict(captures=2,replays=15,greedy_replays=14,block_table_graph_replays=15,
               block_table_graph_updates=13,keys=["32x256:block","32x256:greedy:block"])
        self.assertTrue(graph_proof(s,14,True))
        self.assertFalse(graph_proof(s,13,True))


@unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("triton"),
                     "PyTorch and Triton required")
class GPU(unittest.TestCase):
    def test_ragged_graph_refresh_and_slot_ownership(self):
        import torch
        from isocline_infer.engine.batched_graph import BatchedDecodeGraphs
        from isocline_infer.engine.packed_metadata import build_compact_batch,build_packed_batch
        from isocline_infer.memory.paged_cache import PagedKVCache
        from isocline_infer.models.native_decode import decode_attention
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
        flags[RAGGED_FLAG]="1"
        with torch.inference_mode(),patch.dict("os.environ",flags):
            torch.manual_seed(95)
            cfg=SimpleNamespace(num_hidden_layers=1,num_key_value_heads=2,head_dim=64)
            cache=PagedKVCache(cfg,num_blocks=8192,block_size=16,device="cuda",dtype=torch.float16)
            cache.keys.normal_(0,.25);cache.values.normal_(0,.25)
            for b in (32,64):
                q=torch.randn(1,14,b,64,device="cuda",dtype=torch.float16)
                def forward(batch,cache,decode_metadata):
                    x=q+(batch.positions[None,None,:,None]%7).to(q.dtype)*.01
                    x=x+(batch.input_ids[:,None,:,None]%11).to(q.dtype)*.01
                    return decode_attention(x,cache,0,decode_metadata).transpose(1,2).reshape(b,-1)
                registry=BatchedDecodeGraphs(SimpleNamespace(forward_batch=forward),cache,
                                             torch.device("cuda"))
                frozen=saved=None
                for greedy in (False,True):
                    for step,w in enumerate((225,239,255)):
                        items=fixture(b,w,seed=50+step)
                        items=[items[i] for i in row_order(b,step)]
                        batch,_=build_compact_batch(Cache(),items,"cuda",allow_block_table=True)
                        ref,_=build_packed_batch(Cache(),items,"cuda")
                        self.assertIsNone(batch.dense_decode_slots)
                        self.assertTrue(batch.block_decode_metadata.ragged)
                        for k in ("input_ids","positions","write_slots","last_indices"):
                            self.assertTrue(torch.equal(getattr(batch,k),getattr(ref,k)))
                        for a,z in zip(batch.segments,ref.segments):
                            self.assertTrue(torch.equal(a.read_slots,z.read_slots))
                            self.assertTrue(bool((a.read_slots>=0).all()))
                        expected=forward(batch,cache,batch.block_decode_metadata)
                        if greedy:
                            expected=expected.argmax(-1)
                        out=registry.try_forward(batch,greedy=greedy)
                        self.assertTrue(torch.equal(out,expected))
                        if saved is None:
                            saved=out;frozen=out.clone()
                        self.assertTrue(torch.equal(saved,frozen))
                stats=registry.stats()
                self.assertEqual(stats["captures"],2)
                self.assertEqual(stats["block_table_graph_replays"],6)
                self.assertEqual(stats["block_table_graph_updates"],4)
                self.assertEqual(stats["scratch_slots"],0)
                self.assertEqual(set(stats["keys"]),{f"{b}x256:block",f"{b}x256:greedy:block"})
                del registry,saved,frozen,out,expected
                torch.cuda.empty_cache()
