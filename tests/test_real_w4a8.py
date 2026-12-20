import unittest
from benchmarks.run_real_w4a8 import parse_cases,tiles,rank,baseline_tile,DEFAULT_CASES

try:
    import torch
    import triton
except ImportError:
    torch=None


class Policy(unittest.TestCase):
    def test_cases_and_tiles(self):
        self.assertEqual(len(parse_cases(DEFAULT_CASES)),6)
        for bad in ([],["head:64"],["head:1","head:1"]):
            with self.assertRaises(ValueError): parse_cases(bad)
        for kind,m in parse_cases(DEFAULT_CASES):
            for g in (0,64,128):
                ts=tiles(m,g)
                self.assertEqual(len(ts),len(set(ts)))
                for bm,bn,bk,w,s in ts:
                    self.assertIn(bm,(16,32,64))
                    self.assertIn(bn,(64,128))
                    self.assertIn(bk,(64,128))
                    if g: self.assertEqual(bk,g)
        self.assertEqual(baseline_tile("head",32,896,151936),(32,128,128,4,2))
        self.assertEqual(baseline_tile("down",4096,4864,896),(64,128,64,4,3))

    def test_rank(self):
        def row(gain,exact=True,stable=True,mma=True):
            return dict(status="ok",kernel_exact=exact,int8_mma_ptx=mma,
                        tile=[32,64,128,4,2],comparison=dict(speedup=gain,stable=stable))
        a=dict(candidates={"fast":row(1.2),"wrong":row(2,exact=False),
                           "drift":row(1.8,stable=False),"non_mma":row(3,mma=False)})
        b=dict(candidates={"fast":row(1.1),"wrong":row(2),"drift":row(1.8),"non_mma":row(3)})
        self.assertEqual([r["candidate"] for r in rank([a,b])],["fast"])
        self.assertAlmostEqual(rank([a,b])[0]["min_speedup"],1.1)
        with self.assertRaises(ValueError): rank([a])


@unittest.skipIf(torch is None,"PyTorch/Triton unavailable")
class GPU(unittest.TestCase):
    def setUp(self):
        if not torch.cuda.is_available() or torch.cuda.get_device_capability(0)!=(8,6):
            self.skipTest("SM86 CUDA required")
        torch.manual_seed(421)
        torch.backends.cuda.matmul.allow_tf32=False

    def test_pack_signed_nibbles_and_zero_group(self):
        from isocline_infer.kernels.w4a8_triton import quantize_weights,unpack_weights
        w=torch.zeros(3,128,device="cuda",dtype=torch.float16)
        w[0,:8]=torch.tensor([-7,-6,-1,0,1,2,6,7],device="cuda",dtype=torch.float16)
        packed,s=quantize_weights(w,group_size=64,chunk_rows=2)
        q=unpack_weights(packed)
        self.assertTrue(torch.equal(q,w.to(torch.int8)))
        self.assertEqual(packed.shape,(3,64))
        self.assertEqual(s.shape,(2,3))
        self.assertTrue(torch.equal(s,torch.ones_like(s)))
        self.assertEqual(packed[0,:4].tolist(),[0xA9,0x0F,0x21,0x76])

    def test_integer_math_channel_and_groups(self):
        from isocline_infer.kernels.w4a8_triton import quantize_weights,unpack_weights,linear
        from benchmarks.run_real_w4a8 import packed_reference,projection_error
        from benchmarks.run_real_w8a8_gemm import bitwise
        from benchmarks.run_w8a8_preflight import kernel_has_int8_mma
        w=torch.randn(73,896,device="cuda",dtype=torch.float16)*.1
        x=torch.randn(17,896,device="cuda",dtype=torch.float16)
        scale=torch.rand(896,device="cuda",dtype=torch.float32)+.2
        inv=scale.reciprocal().contiguous()
        idx=torch.arange(73,device="cuda")
        with torch.inference_mode():
            for g in (0,64,128):
                packed,s=quantize_weights(w,group_size=g,input_scale=scale,chunk_rows=19)
                # Separate pack oracle from the GEMM oracle.
                group=g or 896
                ws=(w.float()*scale[None,:]).reshape(73,896//group,group)
                peak=ws.abs().amax(-1)
                expected_s=torch.where(peak==0,torch.ones_like(peak),peak/7.)
                expected_q=torch.round(ws/expected_s.unsqueeze(-1)).clamp(-7,7).to(torch.int8).reshape(73,896)
                self.assertTrue(torch.equal(unpack_weights(packed),expected_q))
                self.assertTrue(torch.equal(s,expected_s.t()))
                ref=packed_reference(torch,x,packed,s,g,inv,idx)
                tile=(32,64,g or 128,4,2)
                got,h=linear(x,packed,s,group_size=g,tile=tile,inverse_scale=inv,return_kernel=True)
                self.assertTrue(bitwise(torch,got,ref),f"group {g}, max error {(got.float()-ref.float()).abs().max()}")
                self.assertTrue(kernel_has_int8_mma(h)[0])
                self.assertEqual(projection_error(torch,ref,got,"head")["top1_mismatches"],0)

    def test_cuda_graph_replay_updates(self):
        from isocline_infer.kernels.w4a8_triton import quantize_weights,linear
        from benchmarks.run_real_w4a8 import packed_reference
        from benchmarks.run_real_w8a8_gemm import bitwise
        w=torch.randn(96,896,device="cuda",dtype=torch.float16)
        x=torch.randn(32,896,device="cuda",dtype=torch.float16)
        packed,s=quantize_weights(w,group_size=128)
        tile=(32,64,128,4,2)
        with torch.inference_mode():
            stream=torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                linear(x,packed,s,group_size=128,tile=tile)
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph,stream=stream):
                got=linear(x,packed,s,group_size=128,tile=tile)
            x.copy_(torch.randn_like(x))
            graph.replay()
            torch.cuda.synchronize()
            ref=packed_reference(torch,x,packed,s,128,None,torch.arange(96,device="cuda"))
            self.assertTrue(bitwise(torch,ref,got))
            with self.assertRaises(ValueError):
                linear(x,packed,s,group_size=64,tile=tile)


if __name__=="__main__":
    unittest.main()
