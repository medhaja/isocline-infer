import unittest
from unittest.mock import patch
from benchmarks.run_paired_kv_gather import parse_shapes,paired_summary

try:
    import torch
    import triton
except ImportError:
    torch=None


class BenchmarkPolicy(unittest.TestCase):
    def test_shapes(self):
        self.assertEqual(parse_shapes(["32x256","4x129"]),[(32,256),(4,129)])
        for v in (["32x1024"],["0x32"],["33x64"],["32x256","32x256"],[]):
            with self.assertRaises(ValueError):
                parse_shapes(v)
    def test_bracket(self):
        a=dict(median_ms=10.,samples_ms=[9.,10.,11.])
        b=dict(median_ms=10.1,samples_ms=[10.,10.1,11.])
        c=dict(median_ms=8.,samples_ms=[8.,8.,8.])
        r=paired_summary(a,b,c)
        self.assertTrue(r["stable"])
        self.assertAlmostEqual(r["speedup"],10.05/8)
        self.assertFalse(paired_summary(a,dict(median_ms=12.,samples_ms=[12.]),c)["stable"])


@unittest.skipIf(torch is None,"PyTorch/Triton unavailable")
class AttentionGPU(unittest.TestCase):
    def test_gather_direct_and_graph_updates(self):
        if not torch.cuda.is_available() or torch.cuda.get_device_capability(0)!=(8,6):
            self.skipTest("SM86 required")
        from isocline_infer.kernels.paired_kv_gather import gather_pair,direct_gqa
        from benchmarks.run_paired_kv_gather import (SyntheticCache,physical_metadata,
                                                     reference_gather,attention_from_gather,errors)
        from isocline_infer.models.paged_attention import vectorized_decode_attention
        torch.manual_seed(21)
        with patch.dict("os.environ",{"ISOCLINE_INFER_ATTENTION_PRECISION":"legacy"}),torch.inference_mode():
            cache=SyntheticCache(torch.randn(1,16384,2,64,device="cuda",dtype=torch.float16),
                                 torch.randn(1,16384,2,64,device="cuda",dtype=torch.float16))
            k,v=cache.keys[0],cache.values[0]
            for b,w in ((1,65),(4,129),(32,256)):
                slots,valid,_=physical_metadata(torch,b,w,seed=1)
                q=torch.randn(1,b,14,64,device="cuda",dtype=torch.float16).transpose(1,2)
                rk,rv=reference_gather(cache,0,slots,b,w)
                ref=vectorized_decode_attention(q,cache,0,(slots,valid))
                for hm in (False,True):
                    for block in (4,8,16,32):
                        kk,vv=gather_pair(k,v,slots,b,w,head_major=hm,block_rows=block)
                        self.assertTrue(torch.equal(kk,rk) and torch.equal(vv,rv))
                        self.assertLessEqual(errors(torch,ref,attention_from_gather(torch,q,kk,vv,valid))["relative_rmse"],.002)
                out,h=direct_gqa(q,k,v,slots,valid,return_kernel=True)
                self.assertIn("mma.sync",h.asm.get("ptx",""))
                self.assertLessEqual(errors(torch,ref,out)["relative_rmse"],.002)
                if (b,w)==(32,256):
                    stream=torch.cuda.Stream()
                    stream.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(stream):
                        gather_pair(k,v,slots,b,w,head_major=True)
                        direct_gqa(q,k,v,slots,valid)
                    torch.cuda.current_stream().wait_stream(stream)
                    torch.cuda.synchronize()
                    graph=torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph,stream=stream):
                        gk,gv=gather_pair(k,v,slots,b,w,head_major=True)
                        got=direct_gqa(q,k,v,slots,valid)
                    # Replay with a different page map and query. No stale
                    # slot indices, lengths or query values may be captured.
                    next_slots,next_valid,_=physical_metadata(torch,b,w,seed=2,ragged=False)
                    slots.copy_(next_slots)
                    valid.copy_(next_valid)
                    q.copy_(torch.randn_like(q))
                    graph.replay()
                    torch.cuda.synchronize()
                    rk,rv=reference_gather(cache,0,slots,b,w)
                    self.assertTrue(torch.equal(gk,rk) and torch.equal(gv,rv))
                    ref=vectorized_decode_attention(q,cache,0,(slots,valid))
                    self.assertLessEqual(errors(torch,ref,got)["relative_rmse"],.002)
