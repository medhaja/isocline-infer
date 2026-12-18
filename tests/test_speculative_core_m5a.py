"""CPU-only algorithm and real allocator tests, no torch required."""
import random
import unittest
from isocline_infer.memory.block_allocator import BlockAllocator
from isocline_infer.memory.sequence import SequenceState
from isocline_infer.engine.speculative import (
    GreedyRequest,SpeculativeGenerator,lookup_draft,select_verified,truncate_committed,
)


class FakeCache:
    def __init__(self,n=64,block_size=4):
        self.allocator=BlockAllocator(n);self.block_size=block_size
        self.requests={};self.data={}
    def validate_state(self,s):
        if s.closed or self.requests.get(s.request_id) is not s:raise RuntimeError("Invalid state")
    def create(self,rid):
        s=SequenceState(rid,self.block_size);self.requests[rid]=s;return s
    def append(self,s,ids):
        self.validate_state(s)
        needed=s.required_blocks(s.length+len(ids))-s.num_blocks
        if needed:s.block_table.extend(self.allocator.allocate(needed))
        for i,t in enumerate(ids):self.data[s.physical_slot(s.length+i)]=t
        s.length+=len(ids)
    def history(self,s):
        return [self.data[s.physical_slot(i)] for i in range(s.length)]
    def release(self,s):
        truncate_committed(self,s,0);s.closed=True;del self.requests[s.request_id]


class FakeExecutor:
    context_limit=256;vocab_size=32
    def __init__(self,oracle,n=64):
        self.cache=FakeCache(n);self.oracle=oracle;self.failed=False
    def create_request(self,rid):return self.cache.create(rid)
    def release_request(self,s):self.cache.release(s)
    def prefill_greedy(self,work):
        out=[]
        for s,ids in work:
            self.cache.append(s,ids);out.append(self.oracle(self.cache.history(s)))
        return out
    def verify_greedy(self,work):
        out=[]
        for s,ids in work:
            h=self.cache.history(s);row=[]
            for t in ids:
                h.append(t);row.append(self.oracle(h))
            self.cache.append(s,ids);out.append(row)
        return out
    def truncate_after_verify(self,s,n):truncate_committed(self.cache,s,n)


class TestCore(unittest.TestCase):
    def test_lookup_longest(self):
        self.assertEqual(lookup_draft([1,2,3,4,1,2],3),[3,4,1])
        self.assertEqual(lookup_draft([1,2,3,4],4),[])
        self.assertEqual(lookup_draft([1,2,1,2],0),[])
        self.assertEqual(lookup_draft([1,2,3,4,1,2],3,window=3),[])
        self.assertEqual(lookup_draft([1,2,3,4,1,2,3],2),[4,1])
    def test_acceptance(self):
        a=select_verified([3,4,5],[3,4,5,6],8)
        self.assertEqual((a.tokens,a.accepted_draft,a.keep_inputs),((3,4,5,6),3,4))
        a=select_verified([3,4,5],[3,9,5,6],8)
        self.assertEqual((a.tokens,a.accepted_draft,a.keep_inputs),((3,9),1,2))
        a=select_verified([3,4],[9,4,5],8)
        self.assertEqual((a.tokens,a.accepted_draft,a.keep_inputs),((9,),0,1))
        a=select_verified([],[9],1)
        self.assertEqual((a.tokens,a.finish_reason,a.keep_inputs),((9,),"length",1))
    def test_stop_and_limit(self):
        a=select_verified([3,4,5],[3,4,5,6],8,{4})
        self.assertEqual((a.tokens,a.finish_reason,a.keep_inputs),((3,4),"stop",2))
        a=select_verified([3,4,5],[3,4,5,6],2)
        self.assertEqual((a.tokens,a.finish_reason),((3,4),"length"))
        a=select_verified([3],[9,5],8,{9})
        self.assertEqual((a.tokens,a.finish_reason),((9,),"stop"))
    def test_rollback_shared_reference(self):
        c=FakeCache(8);s=c.create("s");c.append(s,list(range(11)))
        parent_block=s.block_table[0];tail=s.block_table[-1]
        c.allocator.retain(parent_block)
        truncate_committed(c,s,5)
        self.assertEqual(c.history(s),list(range(5)))
        self.assertEqual(c.allocator.ref_count(tail),0)
        self.assertEqual(c.allocator.ref_count(parent_block),2)
        c.append(s,[22,23]);self.assertEqual(c.history(s),[0,1,2,3,4,22,23])
        c.release(s);c.allocator.release(parent_block)
        c.allocator.check_invariants();self.assertEqual(c.allocator.num_free,8)
    def test_invalid(self):
        with self.assertRaises(ValueError):select_verified([1],[],3)
        with self.assertRaises(ValueError):lookup_draft([1],-1)
        c=FakeCache();s=c.create("s")
        with self.assertRaises(ValueError):truncate_committed(c,s,1)
    def compare(self,oracle,requests,stop_ids=()):
        a=FakeExecutor(oracle,256);b=FakeExecutor(oracle,256)
        base,bs=SpeculativeGenerator(a,max_draft=0,stop_ids=stop_ids).generate_many(requests)
        spec,ss=SpeculativeGenerator(b,max_draft=4,stop_ids=stop_ids).generate_many(requests)
        self.assertEqual(base,spec)
        for e in (a,b):
            self.assertFalse(e.cache.requests)
            e.cache.allocator.check_invariants()
            self.assertEqual(e.cache.allocator.num_free,256)
        return bs,ss
    def test_high_overlap(self):
        req=[GreedyRequest("a",tuple([0,1,2,3]*4),32)]
        bs,ss=self.compare(lambda h:(h[-1]+1)%4,req)
        self.assertGreater(ss["accepted_draft_tokens"],0)
        self.assertLess(ss["target_decode_calls"],bs["target_decode_calls"])
    def test_wrong_drafts_and_reallocation(self):
        req=[GreedyRequest("a",tuple([2,3,9,1,2]),30)]
        bs,ss=self.compare(lambda h:(h[-1]+1)%4,req)
        self.assertGreater(ss["rolled_back_tokens"],0)
    def test_randomized_ragged_batch(self):
        rnd=random.Random(314)
        for i in range(40):
            req=[GreedyRequest(str(j),tuple(rnd.randrange(6) for _ in range(rnd.randrange(2,17))),
                               rnd.randrange(1,41)) for j in range(1+i%4)]
            self.compare(lambda h:(sum(h)+h[-1]+len(h))%7,req,stop_ids={6} if i%2 else ())
    def test_admission_and_cleanup(self):
        e=FakeExecutor(lambda h:0,n=2)
        with self.assertRaises(RuntimeError):
            SpeculativeGenerator(e).generate_many([GreedyRequest("a",(1,2),20)])
        self.assertFalse(e.cache.requests)
        e=FakeExecutor(lambda h:0)
        def fail(work):raise RuntimeError("injected")
        e.verify_greedy=fail
        with self.assertRaises(RuntimeError):
            SpeculativeGenerator(e).generate_many([GreedyRequest("a",(1,2),5)])
        self.assertFalse(e.cache.requests)
        self.assertEqual(e.cache.allocator.num_free,64)


if __name__=="__main__":unittest.main()
