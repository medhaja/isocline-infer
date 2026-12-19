from types import SimpleNamespace
import unittest
from benchmarks.run_linux_batched_prefill import overrides, active, numerical_gate
from isocline_infer.models.batched_prefill import runs, stats, reset_stats, group_attention

try:
    import torch
except ImportError:
    torch=None


def segments(*rows):
    start=0
    result=[]
    for length,past in rows:
        result.append(SimpleNamespace(start=start,end=start+length,past_length=past))
        start+=length
    return result


class PrefillPolicy(unittest.TestCase):
    def test_partition(self):
        s=segments((128,0),(128,0),(64,0),(128,9),(128,0),(128,0),(1,128))
        self.assertEqual(list(runs(s,705)),[(0,2,128),(2,3,None),(3,4,None),(4,6,128),(6,7,None)])
    def test_bounds(self):
        s=segments(*[(256,0)]*17)
        self.assertEqual(list(runs(s,4352)),[(0,16,256),(16,17,None)])
        self.assertEqual(list(runs(segments((512,0),(512,0)),1024)),[(0,1,None),(1,2,None)])
    def test_bad_partition(self):
        s=segments((128,0),(128,0))
        s[1].start+=1
        with self.assertRaises(ValueError): list(runs(s,256))
    def test_activation(self):
        off=overrides("reference_before")
        for name in ("batched_reference","batched_flash"):
            b=overrides(name)
            self.assertEqual({k for k in b if b[k]!=off[k]},{"ISOCLINE_INFER_BATCH_PREFILL"})
        c=dict(groups=1,segments=2,tokens=256,flash_groups=1)
        self.assertTrue(active("flash",c))
        self.assertFalse(active("reference",c))
        report=dict(max_relative_rmse=0.005,min_cosine=0.99999,top1_mismatches=2,max_reference_margin_on_mismatch=0.01)
        self.assertTrue(numerical_gate(report,"flash",c))
        report["top1_mismatches"]=6
        self.assertFalse(numerical_gate(report,"flash",c))


@unittest.skipIf(torch is None,"PyTorch unavailable")
class PrefillMath(unittest.TestCase):
    def compare(self,device,mode):
        from isocline_infer.models.paged_attention import grouped_attention
        # Include nonzero start offset, non-contiguous tensors and distinct requests.
        with torch.inference_mode():
            torch.manual_seed(17)
            q=torch.randn(1,3*64+7,14,64,device=device,dtype=torch.float16).transpose(1,2)
            k=torch.randn(1,3*64+7,2,64,device=device,dtype=torch.float16).transpose(1,2)
            v=torch.randn_like(k)
            reset_stats()
            out=group_attention(q,k,v,7,199,64,mode)
            ref=torch.cat([grouped_attention(q[:,:,i:i+64],k[:,:,i:i+64],v[:,:,i:i+64])
                           for i in (7,71,135)],dim=2)
            self.assertEqual(out.shape,ref.shape)
            rel=((out.float()-ref.float()).square().mean()/ref.float().square().mean().clamp_min(1e-12)).sqrt()
            self.assertLess(rel.item(),0.005)
            self.assertTrue(active(mode,stats()))
            # Perturb one request; other request outputs must remain identical.
            changed=v.clone()
            changed[:,:,71:135,:]+=3
            other=group_attention(q,k,changed,7,199,64,mode)
            torch.testing.assert_close(other[:,:,:64],out[:,:,:64],rtol=0,atol=0)
            torch.testing.assert_close(other[:,:,128:],out[:,:,128:],rtol=0,atol=0)
            self.assertGreater((other[:,:,64:128]-out[:,:,64:128]).abs().max().item(),1)
    def test_reference_cpu(self):
        self.compare("cpu","reference")
    def test_reference_gpu(self):
        if not torch.cuda.is_available(): self.skipTest("CUDA unavailable")
        self.compare("cuda","reference")
    def test_flash_gpu(self):
        if not torch.cuda.is_available(): self.skipTest("CUDA unavailable")
        self.compare("cuda","flash")
