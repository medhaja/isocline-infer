import unittest
from types import SimpleNamespace as NS
from isocline_infer.engine.cold_prefill_graph import enabled,cold_key,label,ColdPrefillGraphs
from benchmarks.run_linux_cold_prefill_graph import validate_cold_stats,extract_plan


class Tensor:
    def __init__(self,value):
        self.value=value
    def numel(self):
        return len(self.value)
    def copy_(self,other):
        self.value=list(other.value)


def batch(n=1,width=128):
    return NS(num_tokens=n*width,segments=[NS(start=i*width,end=(i+1)*width,
        past_length=0,read_slots=Tensor(list(range(width)))) for i in range(n)])


class Policy(unittest.TestCase):
    def test_flag(self):
        self.assertTrue(enabled("1"))
        self.assertFalse(enabled("0"))
        with self.assertRaises(ValueError):
            enabled("true")

    def test_exact_widths_and_modes(self):
        for b in (1,4):
            self.assertEqual(cold_key(batch(b)),(b,128,False))
            self.assertEqual(label(cold_key(batch(b),True)),f"{b}x128:greedy")
            self.assertNotEqual(cold_key(batch(b)),cold_key(batch(b),True))
        for b in (0,2,3,8,16,32):
            self.assertIsNone(cold_key(batch(b)))
        for length in (1,64,127,129,256):
            self.assertIsNone(cold_key(batch(1,length)))

    def test_history_ragged_invalid_partition(self):
        for field,val in (("past_length",1),("start",1),("end",127),("read_slots",Tensor([]))):
            p=batch(4)
            setattr(p.segments[0],field,val)
            self.assertIsNone(cold_key(p))
        p=batch(4)
        p.num_tokens-=1
        self.assertIsNone(cold_key(p))

    def test_metadata_refresh(self):
        dst,src=batch(),batch()
        for k in ("input_ids","positions","write_slots","last_indices"):
            setattr(dst,k,Tensor([0]))
            setattr(src,k,Tensor([17]))
        src.segments[0].read_slots=Tensor(list(range(200,328)))
        ColdPrefillGraphs._refresh(dst,src)
        for k in ("input_ids","positions","write_slots","last_indices"):
            self.assertEqual(getattr(dst,k).value,[17])
        self.assertEqual(dst.segments[0].read_slots.value,list(range(200,328)))

    def test_replay_stats(self):
        g=dict(replays_by_key={"1x128:greedy":2,"4x128:greedy":3},replays=5,rows=1792,
               captures=2,registry_size=2,capacity=2)
        self.assertEqual(validate_cold_stats(g),g["replays_by_key"])
        g["rows"]-=1
        with self.assertRaises(ValueError):
            validate_cold_stats(g)

    def test_frozen_serving_control(self):
        q=dict(complete=True,all_fixed_budget=True,parity=dict(quality_passed=True),
               comparison=[dict(concurrency=b,prompt_tokens=128,fixed_budget_qualified=True,
                 capacity_matched=True,reference_stable=True,engines=dict(adaptive=dict(speedup_vs_reference=1.12)))
                 for b in (1,4,16)],
               activation=dict(adaptive=dict(native_widths=[1,4,16])),
               plan={str(b):dict(gate_up=[0],down=[1]) for b in (1,4,16)})
        self.assertEqual(set(extract_plan(q)),{1,4})
        q["comparison"][0]["engines"]["adaptive"]["speedup_vs_reference"]=1.05
        with self.assertRaises(ValueError):
            extract_plan(q)


if __name__=="__main__":
    unittest.main()
