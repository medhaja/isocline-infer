import copy
import importlib.util
import unittest
from benchmarks.run_linux_grouped_w8a8 import CONTROL,VARIANTS,name,rank


class Host(unittest.TestCase):
    def test_case_names(self):
        self.assertEqual(len(set(map(name,VARIANTS))),len(VARIANTS))
        self.assertIn((64,"plain",False,(64,64,4,3)),VARIANTS)
        self.assertEqual({v[1] for v in VARIANTS},{"plain","weight","activation"})

    def test_local_joint_gate(self):
        def row(error):
            metric=dict(bitwise_exact=False,relative_rmse=error,max_row_relative_rmse=2*error,
                        min_cosine=.99999)
            return dict(status="ok",precision="w8a8",comparison=dict(stable=True,speedup=1.2),
                        panels=[dict(stage=metric,mlp=metric),dict(stage=metric,mlp=metric)])
        layer=dict(gate=dict(sweeps=[dict(candidates={CONTROL:row(.02),
            "group_good":row(.001),"group_bad":row(.006)}) for _ in range(2)]))
        layers=[copy.deepcopy(layer) for _ in range(3)]
        self.assertEqual([r["name"] for r in rank(layers,"gate")["local_accuracy_speed_candidates"]],
                         ["group_good"])
        layers[1]["gate"]["sweeps"][0]["candidates"]["group_good"]["comparison"]["stable"]=False
        self.assertEqual(rank(layers,"gate")["local_accuracy_speed_candidates"],[])


@unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("triton"),
                     "PyTorch and Triton required")
class GPU(unittest.TestCase):
    def setUp(self):
        import torch
        if not torch.cuda.is_available() or torch.cuda.get_device_capability(0)!=(8,6):
            self.skipTest("SM86 required")
        torch.manual_seed(93)
        torch.backends.cuda.matmul.allow_tf32=False

    def test_quant_group_scales_and_tail(self):
        import torch
        from isocline_infer.kernels.w8a8_grouped import quantize,prepare_weight
        with torch.inference_mode():
            x=torch.randn(17,97,device="cuda",dtype=torch.float16)
            x[0,:32]=0
            x[1,0]=127;x[1,1]=-127
            for g in (32,64,128,256):
                q,r,s=quantize(x,g,residual=True)
                w=prepare_weight(x,g,residual=True)
                self.assertTrue(all(torch.equal(a,b) for a,b in zip((q,r,s),w)))
                self.assertEqual(s.shape,((97+g-1)//g,17))
                for i in range(s.shape[0]):
                    part=x[:,i*g:(i+1)*g].float()
                    sc=s[i,:,None]
                    mx=part.abs().amax(-1,keepdim=True)
                    torch.testing.assert_close(sc,torch.where(mx==0,1.,mx/127),rtol=1e-6,atol=1e-8)
                    hi=q[:,i*g:(i+1)*g].float()
                    lo=r[:,i*g:(i+1)*g].float()
                    self.assertTrue(bool(((hi*sc-part).abs()<=sc*.5001+1e-5).all()))
                    self.assertTrue(bool((((hi+lo/254)*sc-part).abs()<=sc/508+1e-5).all()))
                if g==32:
                    self.assertEqual(float(s[0,0]),1.)
                    self.assertTrue(bool((q[0,:32]==0).all()))
                    self.assertEqual(q[1,:2].tolist(),[127,-127])

    def test_formula_gate_and_integer_mma(self):
        import torch
        from isocline_infer.kernels.w8a8_grouped import quantize,grouped,prepare_weight
        with torch.inference_mode():
            x=torch.randn(35,97,device="cuda",dtype=torch.float16)*.2
            w=torch.randn(134,97,device="cuda",dtype=torch.float16)*.2
            s=torch.linspace(.6,1.4,97,device="cuda")
            inv=s.reciprocal().contiguous()
            for g in (32,64,128):
                a,ar,sa=quantize(x,g,inv,residual=True)
                pack=prepare_weight(w,g,s,residual=True)
                q,r,sw=pack
                for mode in ("plain","activation","weight"):
                    total=torch.zeros(35,134,device="cuda",dtype=torch.float32)
                    for i in range(sa.shape[0]):
                        cols=slice(i*g,(i+1)*g)
                        av=a[:,cols].float();wv=q[:,cols].float()
                        z=av@wv.T
                        if mode=="activation":
                            z=z+(ar[:,cols].float()@wv.T)/254
                        elif mode=="weight":
                            z=z+(av@r[:,cols].float().T)/254
                        total.add_(z*sa[i,:,None]*sw[i,None,:])
                    out,h=grouped(x,pack,g,inverse_scale=inv,mode=mode,return_kernel=True)
                    torch.testing.assert_close(out,total.half(),rtol=.002,atol=.001)
                    self.assertIn("mma.sync",h.asm["ptx"])
                    self.assertIn("s8",h.asm["ptx"])
                    gate,up=total.half().chunk(2,dim=-1)
                    expected=(gate.float()/(1+torch.exp(-gate.float()))).half()*up
                    fused=grouped(x,pack,g,inverse_scale=inv,mode=mode,gate=True)
                    torch.testing.assert_close(fused,expected,rtol=.002,atol=.001)
            with self.assertRaises(ValueError):
                grouped(x,prepare_weight(w,64),64,mode="weight")

    def test_graph_input_refresh(self):
        import torch
        from isocline_infer.kernels.w8a8_grouped import grouped,prepare_weight
        with torch.inference_mode():
            x=torch.randn(1,35,97,device="cuda",dtype=torch.float16)
            w=torch.randn(134,97,device="cuda",dtype=torch.float16)*.1
            pack=prepare_weight(w,64,residual=True)
            stream=torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                grouped(x,pack,64,mode="activation",gate=True)
                grouped(x,pack,64,mode="weight",gate=True)
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph,stream=stream):
                a=grouped(x,pack,64,mode="activation",gate=True)
                b=grouped(x,pack,64,mode="weight",gate=True)
            for _ in range(2):
                x.normal_()
                graph.replay()
                self.assertTrue(torch.equal(a,grouped(x,pack,64,mode="activation",gate=True)))
                self.assertTrue(torch.equal(b,grouped(x,pack,64,mode="weight",gate=True)))
            del graph,a,b
