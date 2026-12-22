import copy
import importlib.util
import unittest
from benchmarks.run_linux_compensated_w8a8 import rank,CONTROL


class Host(unittest.TestCase):
    def test_local_candidate_gate(self):
        def row(err):
            m=dict(bitwise_exact=False,relative_rmse=err,max_row_relative_rmse=2*err,min_cosine=.99999)
            return dict(status="ok",precision="w8a8",comparison=dict(stable=True,speedup=1.15),
                        panels=[dict(stage=m,mlp=m),dict(stage=m,mlp=m)])
        layer=dict(gate=dict(sweeps=[dict(candidates={CONTROL:row(.02),
                "compensated_both":row(.001),"compensated_weight":row(.012)}) for _ in range(2)]))
        layers=[copy.deepcopy(layer) for _ in range(3)]
        ranked=rank(layers,"gate")
        self.assertEqual([r["name"] for r in ranked["local_accuracy_speed_candidates"]],["compensated_both"])
        self.assertAlmostEqual(ranked["local_accuracy_speed_candidates"][0]["max_error_fraction"],.05)
        layers[2]["gate"]["sweeps"][1]["candidates"]["compensated_both"]["comparison"]["stable"]=False
        self.assertEqual(rank(layers,"gate")["local_accuracy_speed_candidates"],[])


@unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("triton"),
                     "PyTorch and Triton required")
class GPU(unittest.TestCase):
    def setUp(self):
        import torch
        if not torch.cuda.is_available() or torch.cuda.get_device_capability(0)!=(8,6):
            self.skipTest("SM86 required")
        torch.manual_seed(742)
        torch.backends.cuda.matmul.allow_tf32=False

    def test_digits_and_tails(self):
        import torch
        from isocline_infer.kernels.w8a8_compensated import activation_digits,weight_digits
        x=torch.randn(35,97,device="cuda",dtype=torch.float16)
        x[0].zero_()
        q,r,s=activation_digits(x)
        wq,wr,ws=weight_digits(x,chunk_rows=13)
        for h,l,sc in ((q,r,s),(wq,wr,ws)):
            self.assertTrue((h[0]==0).all().item() and (l[0]==0).all().item())
            self.assertEqual(float(sc[0]),1.)
            recon=(h.float()+l.float()/254)*sc[:,None]
            err=(recon-x.float()).abs()
            self.assertTrue(bool((err<=sc[:,None]/508+1e-6).all()))

    def test_compensation_and_integer_mma(self):
        import torch
        from isocline_infer.kernels.w8a8_compensated import compensated,weight_digits,activation_digits
        with torch.inference_mode():
            x=torch.randn(35,97,device="cuda",dtype=torch.float16)*.2
            w=torch.randn(134,97,device="cuda",dtype=torch.float16)*.2
            smooth=torch.linspace(.7,1.3,97,device="cuda")
            inv=smooth.reciprocal().contiguous()
            digits=weight_digits(w,smooth)
            a,ar,sa=activation_digits(x,inv)
            q,r,s=digits
            main=a.float()@q.float().T
            ca=ar.float()@q.float().T
            cw=a.float()@r.float().T
            fp=torch.nn.functional.linear(x,w)
            base=(main*sa[:,None]*s[None,:]).half()
            for mode,correction in (("activation",ca),("weight",cw),("both",ca+cw)):
                y,h=compensated(x,digits,inverse_scale=inv,mode=mode,return_kernel=True)
                expected=((main+correction/254)*sa[:,None]*s[None,:]).half()
                torch.testing.assert_close(y,expected,atol=0.002,rtol=0.002)
                self.assertIn("mma.sync",h.asm["ptx"])
                self.assertIn("s8",h.asm["ptx"])
            self.assertLess(float((y.float()-fp.float()).norm()),.15*float((base.float()-fp.float()).norm()))
            gate,up=y.chunk(2,dim=-1)
            target=(gate.float()/(1+torch.exp(-gate.float()))).half()*up
            out=compensated(x,digits,inverse_scale=inv,gate=True,mode="both")
            torch.testing.assert_close(out,target,atol=.002,rtol=.002)

    def test_graph_refresh(self):
        import torch
        from isocline_infer.kernels.w8a8_compensated import compensated,weight_digits
        with torch.inference_mode():
            x=torch.randn(1,35,97,device="cuda",dtype=torch.float16)
            w=torch.randn(134,97,device="cuda",dtype=torch.float16)*.1
            digits=weight_digits(w)
            stream=torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                compensated(x,digits,gate=True)
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()
            g=torch.cuda.CUDAGraph()
            with torch.cuda.graph(g,stream=stream):
                y=compensated(x,digits,gate=True)
            for _ in range(2):
                x.normal_()
                g.replay()
                self.assertTrue(torch.equal(y,compensated(x,digits,gate=True)))
            del g,y
