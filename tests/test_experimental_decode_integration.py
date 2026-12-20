import unittest
from unittest.mock import patch
from types import SimpleNamespace
from benchmarks.run_linux_paired_decode_ablation import activated,logit_gate,nll_gate,overrides
from isocline_infer.models.experimental_decode import select_tile,FLAG,mode

try:
    import torch
    import triton
except ImportError:
    torch=None


class DispatchPolicy(unittest.TestCase):
    def test_flags(self):
        ref=overrides("reference_before")
        for name in ("paired","direct"):
            cand=overrides(name)
            self.assertEqual({k for k in ref if ref[k]!=cand[k]},{FLAG})
        self.assertEqual(ref,overrides("reference_after"))
        self.assertEqual(ref["ISOCLINE_INFER_W8A8_FUSED_GATE_UP"],"0")
        with patch.dict("os.environ",{FLAG:"invalid"}):
            with self.assertRaises(ValueError): mode()
    def test_measured_shapes(self):
        self.assertEqual(select_tile("direct",32,256),4)
        self.assertEqual(select_tile("direct",32,512),8)
        self.assertEqual(select_tile("paired",32,256),32)
        self.assertIsNone(select_tile("paired",8,256))
        self.assertIsNone(select_tile("direct",32,257))
        self.assertIsNone(select_tile("off",32,256))
    def test_activation(self):
        state=dict(mode="direct",host_calls=72,calls_by_shape={"32x256":72})
        self.assertTrue(activated(state,"direct",("32x256",)))
        self.assertFalse(activated(state,"paired"))
        self.assertFalse(activated(state,"direct",("16x256",)))
        self.assertFalse(activated(dict(state,host_calls=73),"direct"))
        self.assertTrue(activated(dict(mode="off",host_calls=0,calls_by_shape={}),"off"))
    def test_gates(self):
        report=dict(checkpoints=1024,exact_logit_rows=1024,max_abs_error=0,top1_mismatches=0,
                    max_relative_rmse=0,min_cosine=1,mean_top5_overlap=1,max_reference_margin_on_mismatch=None)
        self.assertTrue(logit_gate(report,"paired"))
        self.assertTrue(logit_gate(report,"direct"))
        changed=dict(report,exact_logit_rows=1000,max_abs_error=.01,top1_mismatches=1,
                     max_reference_margin_on_mismatch=.03,max_relative_rmse=.001,
                     min_cosine=.99999,mean_top5_overlap=.999)
        self.assertFalse(logit_gate(changed,"paired"))
        self.assertTrue(logit_gate(changed,"direct"))
        self.assertFalse(logit_gate(dict(changed,top1_mismatches=11),"direct"))
        self.assertFalse(logit_gate(dict(changed,max_reference_margin_on_mismatch=.2),"direct"))
        r=dict(tokens=992,nll=5.0)
        self.assertTrue(nll_gate(r,dict(tokens=992,nll=5.005),"direct"))
        self.assertFalse(nll_gate(r,dict(tokens=992,nll=5.005),"paired"))
        self.assertFalse(nll_gate(r,dict(tokens=991,nll=5.0),"direct"))


@unittest.skipIf(torch is None,"PyTorch/Triton unavailable")
class DispatchGPU(unittest.TestCase):
    def test_actual_cache_dispatch(self):
        if not torch.cuda.is_available() or torch.cuda.get_device_capability(0)!=(8,6):
            self.skipTest("SM86 CUDA required")
        from isocline_infer.models import native_decode,experimental_decode
        from isocline_infer.memory.paged_cache import PagedKVCache
        from isocline_infer.models.paged_attention import vectorized_decode_attention
        from benchmarks.run_paired_kv_gather import physical_metadata,errors
        torch.manual_seed(42)
        config=SimpleNamespace(num_hidden_layers=1,num_key_value_heads=2,head_dim=64)
        with patch.object(native_decode,"NATIVE_PAGED_ATTENTION_ENABLED",False),patch.dict(
                "os.environ",{FLAG:"off","ISOCLINE_INFER_ATTENTION_PRECISION":"legacy"}),torch.inference_mode():
            cache=PagedKVCache(config,num_blocks=1024,block_size=16)
            cache.keys.normal_()
            cache.values.normal_()
            q=torch.randn(1,32,14,64,device="cuda",dtype=torch.float16).transpose(1,2)
            metadata=physical_metadata(torch,32,256)[:2]
            ref=vectorized_decode_attention(q,cache,0,metadata)
            for name in ("paired","direct"):
                with patch.dict("os.environ",{FLAG:name}):
                    experimental_decode.reset_stats()
                    y=native_decode.decode_attention(q,cache,0,metadata)
                    self.assertTrue(activated(experimental_decode.stats(),name,("32x256",)))
                    if name=="paired":
                        self.assertTrue(torch.equal(y,ref))
                    else:
                        self.assertLessEqual(errors(torch,ref,y)["relative_rmse"],.002)
                    # Unmeasured shape must fall back with no extra dispatch.
                    small_q=q[:,:,:8,:]
                    small_meta=physical_metadata(torch,8,256)[:2]
                    expected=vectorized_decode_attention(small_q,cache,0,small_meta)
                    actual=native_decode.decode_attention(small_q,cache,0,small_meta)
                    self.assertTrue(torch.equal(expected,actual))
                    self.assertEqual(experimental_decode.stats()["host_calls"],1)
                    with patch.dict("os.environ",{"ISOCLINE_INFER_ATTENTION_PRECISION":"fp32"}):
                        self.assertIsNone(experimental_decode.try_decode(q,cache,0,metadata))
        experimental_decode.reset_stats()
