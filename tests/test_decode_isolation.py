import importlib.util
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from isocline_infer.engine.decode_isolation import FLAG,MAX_DEFERRALS,isolated_indices,next_streak
from isocline_infer.models.block_table_decode import RAGGED_FLAG,DYNAMIC_FLAG
from benchmarks.run_linux_dynamic_scheduler import workload,sequence_comparison,graph_delta,parse_cases

FLAGS={FLAG:"1",RAGGED_FLAG:"1",DYNAMIC_FLAG:"1"}


def mixed(n,*,length=170):
    return [SimpleNamespace(is_decode=True,token_ids=[1],state=SimpleNamespace(length=length))
            for _ in range(n)]+[SimpleNamespace(is_decode=False,token_ids=[2]*128,
                                               state=SimpleNamespace(length=0))]


class Host(unittest.TestCase):
    def test_only_usable_graphs(self):
        key=(32,256,True,"dynamic","block")
        r=SimpleNamespace(dynamic_block_graph=True,entries={},max_graphs=1)
        with patch.dict("os.environ",FLAGS):
            items=mixed(24)
            self.assertEqual(isolated_indices(items,r,16,0,greedy=True),list(range(24)))
            self.assertEqual(isolated_indices(items,r,16,1,greedy=True),list(range(24)))
            self.assertIsNone(isolated_indices(items,r,16,MAX_DEFERRALS,greedy=True))
            self.assertIsNone(isolated_indices(items,r,16,0,greedy=False))
            self.assertIsNone(isolated_indices(mixed(17),r,16,0,greedy=True))
            self.assertIsNone(isolated_indices(mixed(24,length=512),r,16,0,greedy=True))
            self.assertIsNone(isolated_indices(items[:-1],r,16,0,greedy=True))
            r.entries={("other",):None}
            self.assertIsNone(isolated_indices(items,r,16,0,greedy=True))
            r.entries={key:None}
            self.assertEqual(isolated_indices(items,r,16,0,greedy=True),list(range(24)))
            items[0].token_ids=[1,2]
            self.assertIsNone(isolated_indices(items,r,16,0,greedy=True))
        with patch.dict("os.environ",{**FLAGS,DYNAMIC_FLAG:"0"}):
            self.assertIsNone(isolated_indices(mixed(24),r,16,0,greedy=True))

    def test_deferral_credit_requires_prefill_progress(self):
        s=0
        s=next_streak(s,isolated=True,has_prefill=False)
        s=next_streak(s,isolated=False,has_prefill=False)
        s=next_streak(s,isolated=True,has_prefill=False)
        self.assertEqual(s,2)
        self.assertEqual(next_streak(s,isolated=False,has_prefill=False),2)
        self.assertEqual(next_streak(s,isolated=False,has_prefill=True),0)

    def test_work_fixture_and_sequence_gate(self):
        rows=[list(range(i,700+i)) for i in range(12)]
        for b,c in ((32,256),(128,512),(256,256)):
            w=workload(rows,b,c)
            self.assertEqual(len(w),b+b//2)
            self.assertEqual(len({r["id"] for r in w}),len(w))
            self.assertTrue(all(len(r["prompt"])+r["cap"]-1<=c for r in w))
            self.assertGreater(len({len(r["prompt"]) for r in w}),1)
        self.assertEqual(parse_cases(["32:256","128:512"]),((32,256),(128,512)))
        a={"a":[1,2],"b":[3,4]};z={"a":[1,2],"b":[0,4]}
        q=sequence_comparison(a,z)
        self.assertFalse(q["exact"])
        self.assertEqual(q["details"],[dict(request_id="b",first_difference=0,differing_positions=1)])
        self.assertRaises(ValueError,sequence_comparison,a,{"a":[1,2]})

    def test_graph_counter_reconciliation(self):
        fields=("captures","replays","fallbacks","block_table_graph_replays",
                "dynamic_eager_fallbacks","real_rows","padding_rows","dynamic_eager_real_rows")
        a=dict.fromkeys(fields,0);a["fallback_reasons"]={}
        z=dict(a,captures=1,replays=1,fallbacks=1,block_table_graph_replays=1,
               real_rows=24,padding_rows=8,keys=["32x256:greedy:dynamic:block"],registry_size=1,
               fallback_reasons={"prefill_or_mixed":1})
        trace=[dict(kind="decode",graph=1,block_graph=1,padded_eager=0,decode_rows=24),
               dict(kind="mixed",graph=0,block_graph=0,padded_eager=0,decode_rows=24)]
        self.assertEqual(graph_delta(a,z,trace)["direct_graph_decode_rows"],24)
        self.assertRaises(RuntimeError,graph_delta,a,dict(z,replays=2),trace)
        trace[0]["kind"]="mixed"
        self.assertRaises(RuntimeError,graph_delta,a,z,trace)


@unittest.skipUnless(importlib.util.find_spec("torch"),"PyTorch required")
class SchedulerIntegration(unittest.TestCase):
    def test_real_scheduler_defers_at_most_twice_and_preserves_requests(self):
        import torch
        from isocline_infer.engine.scheduler import ContinuousBatchingScheduler
        from isocline_infer.engine.scheduler_config import SchedulerConfig
        from isocline_infer.engine.request import InferenceRequest

        class Executor:
            def __init__(self):
                self.model=SimpleNamespace(config=SimpleNamespace(vocab_size=256,max_position_embeddings=512))
                self.cache=SimpleNamespace(num_blocks=4096,block_size=16,
                    allocator=SimpleNamespace(num_free=4096))
                self.prefix=SimpleNamespace(entries={},allocator=self.cache.allocator)
                self.block_table_decode=True
                self.decode_graphs=SimpleNamespace(dynamic_block_graph=True,
                     entries={(32,256,True,"dynamic","block"):None},max_graphs=2)
                self.graph_greedy=True
                self.max_batch_tokens=self.max_batch_requests=0
                self.live=set()
            def create_request(self,rid):
                self.live.add(rid)
                return SimpleNamespace(request_id=rid,length=0)
            def release_request(self,state):
                self.live.remove(state.request_id)
            def additional_blocks(self,state,count):
                return 0
            def execute_batch(self,items,*,greedy=False):
                assert greedy
                for item in items:
                    item.state.length+=len(item.token_ids)
                self.max_batch_tokens=max(self.max_batch_tokens,sum(len(i.token_ids) for i in items))
                self.max_batch_requests=max(self.max_batch_requests,len(items))
                return torch.full((len(items),),7,dtype=torch.long)

        with patch.dict("os.environ",FLAGS):
            ex=Executor()
            sc=ContinuousBatchingScheduler(ex,SimpleNamespace(stop_token_ids=set()),
                 SchedulerConfig(max_running_requests=32,max_batched_tokens=4096,
                                 prefill_chunk_size=128,enable_prefix_cache=False))
            self.assertTrue(sc.decode_isolation)
            for i in range(24):
                sc.submit(InferenceRequest(str(i),[5]*128,max_new_tokens=10,ignore_eos=True))
            self.assertEqual(len(sc.step()),24)
            pending=InferenceRequest("new",[6]*200,max_new_tokens=5,ignore_eos=True)
            sc.submit(pending)
            for _ in range(2):
                self.assertEqual(len(sc.step()),24)
                self.assertEqual(pending.computed_length,0)
                self.assertIsNone(pending.first_scheduled_time)
            sc.step()
            self.assertEqual(pending.computed_length,128)
            self.assertEqual(sc.stats()["isolated_steps"],2)
            self.assertEqual(sc.isolation_streak,0)
            sc.run_until_complete()
            self.assertEqual(sc.stats()["generated_tokens"],245)
            self.assertEqual(sc.stats()["max_isolation_streak"],2)
            self.assertEqual(len(sc.finished),25)
            self.assertFalse(ex.live)
            self.assertEqual(pending.output_tokens,[7]*5)
