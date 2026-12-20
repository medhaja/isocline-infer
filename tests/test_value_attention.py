import unittest
from types import SimpleNamespace
from unittest.mock import patch

from benchmarks.run_linux_value_attention import overrides,value_activation,quality_gate,heldout_windows
from isocline_infer.models.experimental_decode import FLAG,VALUE_SHAPES,TILES,select_tile,mode

try:
    import torch
    import triton
except ImportError:
    torch=None


class ValuePolicyTests(unittest.TestCase):
    def test_one_factor(self):
        a,b=overrides("reference_before"),overrides("value")
        self.assertEqual(a,overrides("reference_after"))
        self.assertEqual({k for k in a if a[k]!=b[k]},{FLAG})
        self.assertEqual(a["ISOCLINE_INFER_IDLE_COALESCE_MS"],"0")
        self.assertEqual(VALUE_SHAPES,{(16,256),(32,256)})
        with patch.dict("os.environ",{FLAG:"value"}):
            self.assertEqual(mode(),"value")
        for rows,w in TILES:
            self.assertEqual(select_tile("value",rows,w),select_tile("paired",rows,w))
        self.assertIsNone(select_tile("value",8,256))

    def test_activation(self):
        a=dict(mode="value",host_calls=96,calls_by_shape={"4x256":24,"32x256":72},
               value_calls_by_shape={"32x256":72})
        self.assertTrue(value_activation(a,"value",("32x256",)))
        self.assertFalse(value_activation(dict(a,value_calls_by_shape={"32x256":71}),"value"))
        self.assertFalse(value_activation(dict(a,value_calls_by_shape={}),"value"))
        self.assertFalse(value_activation(dict(a,value_calls_by_shape={"32x256":72,"4x256":24}),"value"))
        self.assertFalse(value_activation(a,"value",("16x256",)))
        fallback=dict(mode="value",host_calls=24,calls_by_shape={"4x256":24},value_calls_by_shape={})
        self.assertTrue(value_activation(fallback,"value",("4x256",)))

    def test_quality_threshold_not_relaxed(self):
        r=dict(checkpoints=1024,exact_logit_rows=1024,max_abs_error=0,top1_mismatches=0,
               max_relative_rmse=0,min_cosine=1,mean_top5_overlap=1,max_reference_margin_on_mismatch=None)
        self.assertTrue(quality_gate(r,1))
        self.assertTrue(quality_gate(r,32))
        changed=dict(r,exact_logit_rows=1000,max_abs_error=.01,top1_mismatches=1,
                     max_relative_rmse=.001,min_cosine=.99999,mean_top5_overlap=.999,
                     max_reference_margin_on_mismatch=.03)
        self.assertTrue(quality_gate(changed,32))
        self.assertFalse(quality_gate(changed,4))
        self.assertFalse(quality_gate(dict(changed,top1_mismatches=11),32))
        self.assertFalse(quality_gate(dict(changed,max_relative_rmse=.0101),32))
        self.assertFalse(quality_gate(dict(changed,max_reference_margin_on_mismatch=.101),32))

    def test_real_window_geometry(self):
        class Tok:
            def __init__(self):
                self.i=0
            def encode(self,text):
                self.i+=1
                return list(range(1000*self.i,1000*self.i+220))
        result=heldout_windows(Tok())
        self.assertEqual(len(result),32)
        self.assertTrue(all(len(x)==160 for x in result))
        self.assertEqual(len({tuple(x) for x in result}),32)
        with self.assertRaises(ValueError):
            heldout_windows(SimpleNamespace(encode=lambda text:[1]*174))


@unittest.skipIf(torch is None,"PyTorch/Triton unavailable")
class ValueGPU(unittest.TestCase):
    def test_actual_cache_and_graph(self):
        if not torch.cuda.is_available() or torch.cuda.get_device_capability(0)!=(8,6):
            self.skipTest("SM86 CUDA required")
        from isocline_infer.models import experimental_decode,native_decode
        from isocline_infer.memory.paged_cache import PagedKVCache
        from isocline_infer.models.paged_attention import vectorized_decode_attention
        from benchmarks.run_paired_kv_gather import physical_metadata,errors
        cfg=SimpleNamespace(num_hidden_layers=1,num_key_value_heads=2,head_dim=64)
        torch.manual_seed(440)
        with torch.inference_mode(),patch.object(native_decode,"NATIVE_PAGED_ATTENTION_ENABLED",False),patch.dict(
                "os.environ",{FLAG:"value","ISOCLINE_INFER_ATTENTION_PRECISION":"legacy"}):
            cache=PagedKVCache(cfg,num_blocks=1024,block_size=16)
            cache.keys.normal_()
            cache.values.normal_()
            for b,w in ((4,256),(16,256),(32,256),(32,128)):
                q=torch.randn(1,b,14,64,device="cuda",dtype=torch.float16).transpose(1,2)
                slots,valid=physical_metadata(torch,b,w)[:2]
                experimental_decode.reset_stats()
                ref=vectorized_decode_attention(q,cache,0,(slots,valid))
                y=native_decode.decode_attention(q,cache,0,(slots,valid))
                state=experimental_decode.stats()
                self.assertTrue(value_activation(state,"value",(f"{b}x{w}",)))
                if (b,w) in VALUE_SHAPES:
                    self.assertLessEqual(errors(torch,ref,y)["relative_rmse"],.002)
                else:
                    self.assertTrue(torch.equal(y,ref))
                if (b,w)!=(32,256):
                    continue
                stream=torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    native_decode.decode_attention(q,cache,0,(slots,valid))
                torch.cuda.current_stream().wait_stream(stream)
                torch.cuda.synchronize()
                graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph,stream=stream):
                    y=native_decode.decode_attention(q,cache,0,(slots,valid))
                s2,v2=physical_metadata(torch,b,w,seed=9)[:2]
                slots.copy_(s2)
                valid.copy_(v2)
                q.copy_(torch.randn_like(q))
                graph.replay()
                torch.cuda.synchronize()
                ref=vectorized_decode_attention(q,cache,0,(slots,valid))
                self.assertLessEqual(errors(torch,ref,y)["relative_rmse"],.002)
        experimental_decode.reset_stats()


if __name__=="__main__":
    unittest.main()
