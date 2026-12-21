import importlib.util
import random
import unittest
from types import SimpleNamespace

from isocline_infer.engine.packed_metadata import plan_metadata,plan_compact
from test_packed_batch_metadata_host import State,Cache


def fixture(n,past,seed=93):
    rng=random.Random(seed)
    return [SimpleNamespace(state=State(str(i),past,rng.sample(range(8192),(past+16)//16)),
                            token_ids=[i+1],is_decode=True) for i in range(n)]


class CompactHost(unittest.TestCase):
    def test_fragmented_and_shared_block_tables(self):
        for n,past in ((64,255),(128,510),(256,255),(33,16),(33,17)):
            items=fixture(n,past)
            items[1].state.block_table[0]=items[0].state.block_table[0]
            t,p,w,l,table,nblocks,width=plan_compact(Cache(),items)
            rt,rp,rw,rl,reads,_=plan_metadata(Cache(),items)
            self.assertEqual((t,p,w,l),(rt,rp,rw,rl))
            expected=[]
            for i in range(n):
                slots=[16*b+j for b in table[i*nblocks:(i+1)*nblocks] for j in range(16)]
                expected.extend(slots[:width])
            self.assertEqual(expected,reads)
            self.assertLess(len(t)+len(p)+len(w)+len(l)+len(table),
                            len(rt)+len(rp)+len(rw)+len(rl)+len(reads))

    def test_unsupported_and_invalid(self):
        self.assertIsNone(plan_compact(Cache(),fixture(32,15)))
        self.assertIsNone(plan_compact(Cache(),fixture(128,1023)))
        items=fixture(64,31)
        items[0].is_decode=False
        self.assertIsNone(plan_compact(Cache(),items))
        items=fixture(64,31)
        items[0].state.length=30
        self.assertIsNone(plan_compact(Cache(),items))
        items=fixture(64,31)
        items[0].state.closed=True
        with self.assertRaises(RuntimeError):
            plan_compact(Cache(),items)
        items=fixture(64,31)
        items[0].state.block_table.pop()
        with self.assertRaises(ValueError):
            plan_compact(Cache(),items)

    def test_ablation_pair_bookkeeping(self):
        import os
        from unittest.mock import patch
        from benchmarks import run_linux_scaling_preflight as bench
        def run(compact):
            cfg=SimpleNamespace(compact_ablation=compact,gpu_warmup=2,gpu_steps=4)
            q={"cases":[]}
            def fake(torch,model,b,c,warmup,steps,*,probe_sink):
                active=os.environ.get("ISOCLINE_INFER_COMPACT_DECODE_METADATA" if compact
                                      else "ISOCLINE_INFER_CHUNKED_DECODE")=="1"
                probe_sink["id"]=int(active)
                return {"status":"ok","executor_output_tps":200 if active else 100,
                        "chunked":{"host_builds":7 if active and not compact else 0},
                        "packed_metadata":{"int64_values":100 if active and compact else 1600,
                                           "compact_builds":7 if active and compact else 0}}
            with patch.dict("os.environ",{}),patch.object(bench,"gpu_case",fake),patch.object(
                bench,"compare_probes",lambda *_:{"passed":True,"max_abs_error":0}):
                bench.run_chunked_ablation(None,None,cfg,[(128,512 if compact else 1024)],q,lambda:None)
            self.assertTrue(q["cases"][0]["correctness_qualified"])
            self.assertTrue(q["cases"][0]["speed_qualified"])
            self.assertEqual(q["cases"][0]["min_speedup"],2)
        run(True)
        run(False)



@unittest.skipUnless(importlib.util.find_spec("torch"),"PyTorch unavailable")
class CompactDevice(unittest.TestCase):
    def test_exact_metadata_and_attention(self):
        import torch
        from isocline_infer.engine.packed_metadata import build_compact_batch,build_packed_batch
        from isocline_infer.models.paged_attention import prepare_decode_batch
        from isocline_infer.models.native_decode import decode_attention
        from isocline_infer.memory.paged_cache import PagedKVCache
        from unittest.mock import patch
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        with torch.inference_mode(),patch.dict("os.environ",{
            "ISOCLINE_INFER_EXPERIMENTAL_DECODE":"off",
            "ISOCLINE_INFER_ATTENTION_PRECISION":"legacy"}):
            cfg=SimpleNamespace(num_hidden_layers=1,num_key_value_heads=2,head_dim=64)
            cache=PagedKVCache(cfg,num_blocks=8192,block_size=16,device="cuda")
            cache.keys.normal_(0,.25)
            cache.values.normal_(0,.25)
            # A synthetic block-table fixture is sufficient here. Both
            # builders read identical tables, including a shared prefix.
            for n,past in ((64,255),(128,510),(256,255)):
                items=fixture(n,past)
                items[1].state.block_table[0]=items[0].state.block_table[0]
                a,ac=build_packed_batch(Cache(),items,"cuda")
                b,bc=build_compact_batch(Cache(),items,"cuda")
                self.assertLess(bc,ac)
                for field in ("input_ids","positions","write_slots","last_indices"):
                    self.assertTrue(torch.equal(getattr(a,field),getattr(b,field)))
                for x,y in zip(a.segments,b.segments):
                    self.assertTrue(torch.equal(x.read_slots,y.read_slots))
                m1,m2=prepare_decode_batch(a),prepare_decode_batch(b)
                for x,y in zip(m1,m2):
                    self.assertTrue(torch.equal(x,y))
                q=torch.randn(1,14,n,64,device="cuda",dtype=torch.float16)
                self.assertTrue(torch.equal(decode_attention(q,cache,0,m1),
                                            decode_attention(q,cache,0,m2)))

    def test_trace_metrics(self):
        import torch
        from benchmarks.chunked_decode_trace import attention_errors
        x=torch.ones(1,2,3,4)
        self.assertEqual(attention_errors(torch,x,x)["exact_rows"],3)
        y=x.clone()
        y[:,:,1,:]*=2
        r=attention_errors(torch,x,y)
        self.assertEqual(r["exact_rows"],2)
        self.assertEqual(r["max_relative_rmse"],1.)


if __name__=="__main__":
    unittest.main()
