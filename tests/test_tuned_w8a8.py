import unittest
from unittest.mock import patch
from benchmarks.benchmark_cross_engine import digest
from benchmarks.run_linux_tuned_w8a8 import overrides,tune_activation,tuning_proof
from benchmarks.run_real_w8a8_gemm import candidate_name
from isocline_infer.models.w8a8_policy import (TUNED_GEMM_FLAG as FLAG,TUNED_GEMM_TILES,
    TUNED_GEMM_GEOMETRY,select_tile,select_tuned_tile,tuning_enabled)

try:
    import torch
    import triton
except ImportError:
    torch=None


class Policy(unittest.TestCase):
    def test_exact_shape_guards(self):
        for (kind,m),tile in TUNED_GEMM_TILES.items():
            k,n=TUNED_GEMM_GEOMETRY[kind]
            self.assertEqual(select_tuned_tile(kind,m,k,n,enabled=True,smoothed=True),tile)
            for opts in (dict(enabled=False,smoothed=True),dict(enabled=True,smoothed=False)):
                self.assertIsNone(select_tuned_tile(kind,m,k,n,**opts))
            self.assertIsNone(select_tuned_tile(kind,m,k+1,n,enabled=True,smoothed=True))
        for kind,m,k,n in (("head",4,896,151936),("gate_up",16,896,9728),
                           ("gate_up",4096,896,9728),("down",4096,4864,896)):
            self.assertIsNone(select_tuned_tile(kind,m,k,n,enabled=True,smoothed=True))
        self.assertTrue(tuning_enabled("1"))
        self.assertFalse(tuning_enabled("0"))
        with self.assertRaises(ValueError): tuning_enabled("yes")

    def test_single_factor(self):
        ref=overrides("reference_before")
        self.assertEqual(ref,overrides("reference_after"))
        self.assertEqual({k for k in ref if ref[k]!=overrides("tuned")[k]},{FLAG})
        self.assertEqual(ref[FLAG],"0")

    def test_activation(self):
        regular=dict(head_calls=3,gate_up_calls=72)
        state=dict(enabled=True,host_calls=75,calls_by_shape={"head:32":3,"gate_up:32":72})
        self.assertTrue(tune_activation(state,regular,True,("head:32","gate_up:32"),exact_shapes=True))
        self.assertFalse(tune_activation(state,regular,False))
        self.assertFalse(tune_activation(state,regular,True,("head:16",)))
        self.assertFalse(tune_activation(state,dict(head_calls=2,gate_up_calls=72),True))
        self.assertFalse(tune_activation(dict(state,host_calls=74),regular,True))
        self.assertFalse(tune_activation(state,regular,True,("head:32",),exact_shapes=True))
        self.assertTrue(tune_activation(dict(enabled=True,host_calls=0,calls_by_shape={}),regular,True,(),exact_shapes=True))

    def test_measured_proof(self):
        manifest={"cases":[]}
        proof=dict(runtime={},prompt_ids_sha256="abc",calibration=dict(calibration_sha256="a",alpha=.5,projections=49,tokens=1468))
        q=dict(complete=True,model="/model",runtime={},workload_sha256=digest(manifest),
               prompt_sha256=["abc","def"],calibration=proof["calibration"],results={})
        timing=lambda ms:dict(median_ms=ms,samples_ms=[ms]*3)
        for (kind,m),tile in TUNED_GEMM_TILES.items():
            k,n=TUNED_GEMM_GEOMETRY[kind]
            row=dict(status="ok",bitwise_exact=True,exact_panels=[True,True],int8_mma_ptx=True,tile=list(tile),timing=timing(.8))
            sweep=dict(reference_before=timing(1),reference_after=timing(1),
                       candidates={candidate_name(tile):row})
            q["results"][f"{kind}:{m}"]=dict(kind=kind,M=m,K=k,N=n,
                                            reference_tile=select_tile(kind,m),sweeps=[sweep,sweep])
        self.assertTrue(tuning_proof(q,proof,manifest,"/model"))
        r=q["results"]["head:1"]["sweeps"][0]
        r["reference_after"]=timing(1.3)
        self.assertFalse(tuning_proof(q,proof,manifest,"/model"))
        r["reference_after"]=timing(1)
        r["candidates"][candidate_name(TUNED_GEMM_TILES["head",1])]["exact_panels"]=[True,False]
        self.assertFalse(tuning_proof(q,proof,manifest,"/model"))


@unittest.skipIf(torch is None,"PyTorch/Triton unavailable")
class GPU(unittest.TestCase):
    def check_gpu(self):
        if not torch.cuda.is_available() or torch.cuda.get_device_capability(0)!=(8,6):
            self.skipTest("SM86 CUDA required")
        torch.manual_seed(414)

    def test_head_dispatch_and_graph(self):
        self.check_gpu()
        from isocline_infer.models.w8a8_model import AdaptiveW8A8Linear,reset_stats,tuned_stats,stats
        source=torch.nn.Linear(896,151936,bias=False,device="cuda",dtype=torch.float16).eval().requires_grad_(False)
        scale=torch.ones(896,device="cuda",dtype=torch.float32)
        candidate=AdaptiveW8A8Linear(source,"head",scale)
        with torch.inference_mode():
            for m in (1,4,16,32):
                x=torch.randn(m,896,device="cuda",dtype=torch.float16)
                with patch.dict("os.environ",{FLAG:"0"}):
                    reset_stats()
                    ref=candidate(x)
                    self.assertFalse(tuned_stats()["calls_by_shape"])
                with patch.dict("os.environ",{FLAG:"1"}):
                    reset_stats()
                    got=candidate(x)
                    self.assertTrue(torch.equal(ref.view(torch.int16),got.view(torch.int16)))
                    req=(f"head:{m}",) if m!=4 else ()
                    self.assertTrue(tune_activation(tuned_stats(),stats(),True,req,exact_shapes=True))
                    if m==32:
                        stream=torch.cuda.Stream()
                        stream.wait_stream(torch.cuda.current_stream())
                        with torch.cuda.stream(stream):
                            candidate(x)
                        torch.cuda.current_stream().wait_stream(stream)
                        torch.cuda.synchronize()
                        graph=torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph,stream=stream):
                            got=candidate(x)
                        x.copy_(torch.randn_like(x))
                        graph.replay()
                        torch.cuda.synchronize()
                        with patch.dict("os.environ",{FLAG:"0"}):
                            ref=candidate(x)
                        self.assertTrue(torch.equal(ref.view(torch.int16),got.view(torch.int16)))
        reset_stats()

    def test_gate_dispatch_and_fallback(self):
        self.check_gpu()
        from isocline_infer.models.w8a8_model import PackedW8A8GateUp,reset_stats,tuned_stats,stats
        def make():
            return torch.nn.Linear(896,4864,bias=False,device="cuda",dtype=torch.float16).eval().requires_grad_(False)
        gate,up=make(),make()
        scale=torch.ones(896,device="cuda",dtype=torch.float32)
        pack=PackedW8A8GateUp(gate,up,scale)
        with torch.inference_mode():
            for m in (16,32,128):
                x=torch.randn(m,896,device="cuda",dtype=torch.float16)
                with patch.dict("os.environ",{FLAG:"0"}):
                    ref=pack(x,gate,up)
                with patch.dict("os.environ",{FLAG:"1"}):
                    reset_stats()
                    got=pack(x,gate,up)
                    self.assertTrue(torch.equal(ref.view(torch.int16),got.view(torch.int16)))
                    self.assertTrue(tune_activation(tuned_stats(),stats(),True,
                                    ("gate_up:32",) if m==32 else (),exact_shapes=True))
        with torch.no_grad(): gate.weight.add_(.01)
        with torch.inference_mode(),patch.dict("os.environ",{FLAG:"1"}):
            reset_stats()
            x=torch.randn(32,896,device="cuda",dtype=torch.float16)
            self.assertIsNone(pack(x,gate,up))
            self.assertEqual(tuned_stats()["host_calls"],0)
        reset_stats()


if __name__=="__main__":
    unittest.main()
