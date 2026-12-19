import unittest
from benchmarks.run_linux_w8a8_ablation import active, numerical_gate,overrides
from isocline_infer.models.w8a8_policy import select_tile,T16,T16W,T32,T64

try:
    import torch
    import triton
except ImportError:
    torch=None


class ModelPolicy(unittest.TestCase):
    def test_shapes(self):
        self.assertEqual(select_tile("head",1),T16)
        self.assertEqual(select_tile("head",32),T16W)
        self.assertIsNone(select_tile("head",33))
        self.assertIsNone(select_tile("gate_up",1))
        self.assertEqual(select_tile("gate_up",4096),T64)
        self.assertIsNone(select_tile("down",32))
        self.assertEqual(select_tile("down",128),T32)
        self.assertEqual(select_tile("down",512),T64)
    def test_activation_and_gate(self):
        counts={"head_calls":1}
        self.assertTrue(active("head",counts))
        self.assertFalse(active("mlp",counts))
        report=dict(max_relative_rmse=0.02,min_cosine=0.999,top1_mismatches=3,checkpoints=100)
        nll=dict(workload=dict(delta_nll=0.09),prose=dict(delta_nll=0.02))
        self.assertTrue(numerical_gate(report,"head",counts,nll))
        nll["workload"]["delta_nll"]=0.11
        self.assertFalse(numerical_gate(report,"head",counts,nll))
    def test_single_factor(self):
        ref=overrides("reference_before")
        for n in ("w8a8_head","w8a8_mlp","w8a8_combined"):
            self.assertEqual({k for k,v in overrides(n).items() if v!=ref[k]},{"ISOCLINE_INFER_W8A8_MODE"})


@unittest.skipIf(torch is None,"PyTorch/Triton unavailable")
class ModelMath(unittest.TestCase):
    def test_head_storage_and_fallback(self):
        if not torch.cuda.is_available(): self.skipTest("CUDA unavailable")
        from isocline_infer.models.w8a8_model import AdaptiveW8A8Linear,stats,reset_stats
        source=torch.nn.Linear(896,128,bias=False,device="cuda",dtype=torch.float16).eval().requires_grad_(False)
        candidate=AdaptiveW8A8Linear(source,"head")
        self.assertIs(candidate.weight,source.weight)
        self.assertEqual(set(candidate.state_dict()),set(source.state_dict()))
        with torch.inference_mode():
            reset_stats()
            x=torch.randn(32,896,device="cuda",dtype=torch.float16)
            y=candidate(x)
            self.assertEqual(y.shape,(32,128))
            self.assertEqual(stats()["head_calls"],1)
            x=torch.randn(33,896,device="cuda",dtype=torch.float16)
            torch.testing.assert_close(candidate(x),source(x),rtol=0,atol=0)
        with torch.no_grad():
            source.weight.add_(0.01)
        with torch.inference_mode():
            x=torch.randn(32,896,device="cuda",dtype=torch.float16)
            torch.testing.assert_close(candidate(x),source(x),rtol=0,atol=0)
    def test_packed_swiglu(self):
        if not torch.cuda.is_available(): self.skipTest("CUDA unavailable")
        from isocline_infer.kernels.w8a8_triton import packed_swiglu
        with torch.inference_mode():
            x=torch.randn(3,2*4864,device="cuda",dtype=torch.float16)
            a,b=x.chunk(2,-1)
            ref=torch.nn.functional.silu(a)*b
            torch.testing.assert_close(packed_swiglu(x),ref,rtol=0.002,atol=0.002)
