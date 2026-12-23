import unittest

from benchmarks.run_linux_dynamic_block_graph import (
    active_order,matched_eager_proof,full_graph_proof)
from benchmarks.run_linux_dynamic_graph_parity import full_parity,pair_timing


class Host(unittest.TestCase):
    def test_full_parity_includes_every_step(self):
        a=dict(order=[2,0],shape=[2,3],dtype="torch.float16",
               sha256="a"*64,tokens=[1,2])
        z=dict(a,sha256="b"*64)
        q=full_parity([a,a],[a,z])
        self.assertFalse(q["bitwise_exact"])
        self.assertEqual(q["mismatch_steps"],[1])
        self.assertEqual(q["rows"],4)
        self.assertEqual(q["greedy"]["mismatches"],0)
        self.assertTrue(full_parity([a,a],[a,a])["bitwise_exact"])
        self.assertRaises(ValueError,full_parity,[a],[dict(a,order=[0,2])])
        self.assertRaises(ValueError,full_parity,[a],[dict(a,sha256="")])

    def test_matched_eager_and_full_graph_proofs(self):
        b,c,steps=64,256,14
        counts=[len(active_order(b,s)) for s in range(steps+1)]
        m=dict(dynamic_eager_fallback_enabled=True,dynamic_eager_fallbacks=len(counts),
               dynamic_eager_real_rows=sum(counts),dynamic_eager_padding_rows=sum(b-n for n in counts),
               captures=0,replays=0,registry_size=0,fallback_reasons={"registry_full":len(counts)})
        self.assertTrue(matched_eager_proof(m,b,steps))
        self.assertFalse(matched_eager_proof(dict(m,registry_size=1),b,steps))
        g=dict(captures=1,replays=len(counts),greedy_replays=0,block_table_graph_replays=len(counts),
               block_table_graph_updates=len(counts)-1,padding_rows=sum(b-n for n in counts),
               real_rows=sum(counts),keys=["64x256:dynamic:block"])
        self.assertTrue(full_graph_proof(g,b,c,steps))
        self.assertFalse(full_graph_proof(dict(g,greedy_replays=1),b,c,steps))

    def test_timing_gate_uses_two_matched_arms(self):
        def arm(tps):
            return dict(status="ok",executor_output_tps=tps)
        s=[dict(matched_eager=arm(100),direct_graph=arm(200)),
           dict(matched_eager=arm(101),direct_graph=arm(201))]
        self.assertTrue(pair_timing(s,"direct_graph","matched_eager")["speed_qualified"])
        s[0]["matched_eager"]=arm(10)
        self.assertFalse(pair_timing(s,"direct_graph","matched_eager")["speed_qualified"])
