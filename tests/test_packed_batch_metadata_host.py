import random
from types import SimpleNamespace
import unittest

from isocline_infer.engine.packed_metadata import plan_metadata


class State:
    def __init__(self, rid, past, blocks, block_size=16):
        self.request_id, self.length, self.block_table = rid,past,blocks
        self.block_size = block_size
        self.closed = False

    @property
    def allocated_slots(self):
        return self.block_size*len(self.block_table)

    def physical_slot(self,pos):
        block,offset=divmod(pos,self.block_size)
        return self.block_table[block]*self.block_size+offset


class Cache:
    block_size=16
    def validate_state(self,state):
        if state.closed:
            raise RuntimeError("closed")


class PackedBatchMetadataHostTests(unittest.TestCase):
    def test_random_fragmented_tables(self):
        rng=random.Random(42)
        for n in (1,2,4,16,32):
            for _ in range(20):
                items=[]
                for i in range(n):
                    past=rng.randrange(0,250)
                    count=rng.randrange(1,39)
                    blocks=rng.sample(range(1024),(past+count+15)//16)
                    items.append(SimpleNamespace(state=State(str(i),past,blocks),
                                                 token_ids=list(range(count))))
                tokens,positions,writes,last,reads,specs=plan_metadata(Cache(),items)
                expected_tokens=[]; expected_positions=[]; expected_writes=[]; expected_reads=[]
                expected_last=[]; expected_specs=[]
                for item in items:
                    s=item.state
                    start=len(expected_tokens)
                    end=s.length+len(item.token_ids)
                    expected_tokens.extend(item.token_ids)
                    expected_positions.extend(range(s.length,end))
                    expected_writes.extend(s.physical_slot(i) for i in range(s.length,end))
                    expected_specs.append((s.request_id,start,len(expected_tokens),s.length,
                                           len(expected_reads),end))
                    expected_reads.extend(s.physical_slot(i) for i in range(end))
                    expected_last.append(len(expected_tokens)-1)
                self.assertEqual((tokens,positions,writes,last,reads,specs),
                    (expected_tokens,expected_positions,expected_writes,expected_last,
                     expected_reads,expected_specs))

    def test_shared_prefix_tables(self):
        a=State("a",16,[12,18]); b=State("b",16,[12,21])
        *_,reads,specs=plan_metadata(Cache(),[
            SimpleNamespace(state=a,token_ids=[1]),SimpleNamespace(state=b,token_ids=[2])])
        self.assertEqual(reads[:16],reads[17:33])
        self.assertNotEqual(reads[16],reads[33])
        self.assertEqual(specs[1][-2:],(17,17))

    def test_invalid_mapping(self):
        for state,tokens in [(State("bad",16,[3]),[1]),(State("empty",0,[1]),[]),
                             (State("negative",-1,[1]),[1])]:
            with self.assertRaises(ValueError):
                plan_metadata(Cache(),[SimpleNamespace(state=state,token_ids=tokens)])
        closed=State("closed",0,[1]);closed.closed=True
        with self.assertRaises(RuntimeError):
            plan_metadata(Cache(),[SimpleNamespace(state=closed,token_ids=[1])])


if __name__=="__main__":
    unittest.main()
