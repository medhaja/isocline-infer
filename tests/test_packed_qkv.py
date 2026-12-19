import unittest
from benchmarks.run_linux_qkv_ablation import overrides, verify_activation, MARKER

try:
    import torch
except ImportError:
    torch = None


class QKVPolicy(unittest.TestCase):
    def test_single_factor(self):
        a,b=overrides("reference_before"),overrides("packed_qkv")
        self.assertEqual({k for k in a if a[k]!=b[k]},{"ISOCLINE_INFER_PACKED_QKV"})
        self.assertEqual(a,overrides("reference_after"))
    def test_activation(self):
        metrics={"scheduler":{"iterations":2,"kv":{
            "packed_batch_metadata":{"builds":2,"int64_values":10},
            "decode_graphs":{"fused_metadata_enabled":False,"fused_metadata_updates":0}}}}
        self.assertTrue(verify_activation("packed_qkv",MARKER,metrics)["packed_qkv_initialized"])
        self.assertFalse(verify_activation("reference_before","",metrics)["packed_qkv_initialized"])
        with self.assertRaises(ValueError): verify_activation("packed_qkv","",metrics)
        with self.assertRaises(ValueError): verify_activation("reference_after",MARKER,metrics)


@unittest.skipIf(torch is None,"PyTorch unavailable")
class QKVStorage(unittest.TestCase):
    def make(self, device="cpu"):
        from isocline_infer.models.attention import Attention
        return Attention().to(device=device,dtype=torch.float16).eval().requires_grad_(False)

    def test_storage_and_schema(self):
        m=self.make()
        old={k:v.clone() for k,v in m.state_dict().items()}
        m.pack_qkv()
        self.assertTrue(m._packed_qkv_aliases_valid())
        self.assertEqual(set(old),set(m.state_dict()))
        for k,v in m.state_dict().items():
            torch.testing.assert_close(v,old[k],rtol=0,atol=0)
        with torch.no_grad():
            m.q_proj.weight[0,0]=0.5
        self.assertEqual(m._packed_qkv_weight[0,0].item(),0.5)
        m.load_state_dict(old,assign=True)
        self.assertFalse(m._packed_qkv_aliases_valid())

    def test_training_rejected(self):
        m=self.make().train()
        with self.assertRaises(ValueError): m.pack_qkv()

    def test_cuda_dispatch_and_graph(self):
        if not torch.cuda.is_available(): self.skipTest("CUDA unavailable")
        m=self.make("cuda")
        m.pack_qkv()
        for rows in (1,8,32,128,512,1024,4096):
            with self.subTest(rows=rows),torch.inference_mode():
                x=torch.randn(1,rows,896,device="cuda",dtype=torch.float16)
                ref=(m.q_proj(x),m.k_proj(x),m.v_proj(x))
                self.assertEqual(m._use_packed_qkv(x),rows in m.PACKED_QKV_ROWS)
                actual=m._project_qkv(x)
                for a,r in zip(actual,ref):
                    rmse=((a.float()-r.float()).square().mean()/r.float().square().mean().clamp_min(1e-12)).sqrt()
                    self.assertLessEqual(rmse.item(),0.0015)
                    self.assertEqual(a.shape,r.shape)
                if rows==32:
                    stream=torch.cuda.Stream()
                    stream.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(stream):
                        m._project_qkv(x)
                    torch.cuda.current_stream().wait_stream(stream)
                    graph=torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph,stream=stream):
                        captured=m._project_qkv(x)
                    graph.replay()
                    torch.cuda.synchronize()
                    for a,r in zip(captured,actual):
                        torch.testing.assert_close(a,r,rtol=0,atol=0)
