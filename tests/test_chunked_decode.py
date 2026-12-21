"""Bounded gather policy and numerical parity of the actual dispatch."""
import importlib.util
import random
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from isocline_infer.models.chunked_decode import CAP, ranges, DecodeChunks, reset_stats, stats


class ChunkPolicy(unittest.TestCase):
    def test_cliff_shapes(self):
        self.assertEqual(ranges([1024]*128), ((0,64),(64,128)))
        self.assertEqual(ranges([512]*256), ((0,128),(128,256)))
        self.assertEqual(ranges([512]*128), ((0,128),))
        self.assertEqual(ranges([1024]*256), ((0,64),(64,128),(128,192),(192,256)))

    def test_random_ragged_guard(self):
        rng=random.Random(91)
        for _ in range(100):
            lengths=[rng.randrange(1,2049) for _ in range(rng.randrange(1,257))]
            chunks=ranges(lengths)
            self.assertEqual([i for a,b in chunks for i in range(a,b)],list(range(len(lengths))))
            for a,b in chunks:
                part=lengths[a:b]
                padded=len(part)*max(part)
                self.assertLessEqual(padded,CAP)
                self.assertLessEqual(padded,2*sum(part))

    def test_invalid_and_oversized(self):
        for lengths in ([],[0],[-1,1],[CAP+1],[1,CAP+1]):
            self.assertIsNone(ranges(lengths))
        self.assertIsNone(ranges([1],cap=0))


@unittest.skipUnless(importlib.util.find_spec("torch"),"PyTorch unavailable")
class MetadataAndAttention(unittest.TestCase):
    def make_batch(self,torch,lengths,device):
        from isocline_infer.engine.batch import BatchSegment
        # Non-contiguous physical slots, overlapping histories (read-only),
        # and nontrivial padding. No invalid positions are dereferenced.
        segments=[]
        for i,n in enumerate(lengths):
            s=(torch.arange(n,device=device,dtype=torch.long)*17+i*31)%2048
            segments.append(BatchSegment(str(i),i,i+1,n-1,s))
        return SimpleNamespace(num_tokens=len(segments),segments=segments)

    def test_metadata_and_no_opt_in(self):
        import torch
        from isocline_infer.models.paged_attention import prepare_decode_batch
        b=self.make_batch(torch,[1024]*127+[1008],"cpu")
        reset_stats()
        self.assertIsNone(prepare_decode_batch(b))
        meta=prepare_decode_batch(b,chunked=True)
        self.assertIsInstance(meta,DecodeChunks)
        self.assertEqual(stats()["host_builds"],1)
        for a,z,slots,valid in meta.entries:
            self.assertEqual(slots.numel(),valid.numel())
            self.assertLessEqual(slots.numel(),CAP)
            slots=slots.reshape(valid.shape)
            for j,s in enumerate(b.segments[a:z]):
                self.assertTrue(torch.equal(slots[j,valid[j]],s.read_slots))
                self.assertTrue(torch.all(slots[j,~valid[j]]==s.read_slots[0]).item())
        small=self.make_batch(torch,[32,17],"cpu")
        normal=prepare_decode_batch(small)
        opt=prepare_decode_batch(small,chunked=True)
        self.assertTrue(all(torch.equal(a,b) for a,b in zip(normal,opt)))
        # A multi-token prefill row or a cold prompt must never be chunked.
        b.segments[0].past_length=0
        self.assertIsNone(prepare_decode_batch(b,chunked=True))

    def test_gpu_chunked_vs_request_reference(self):
        import torch
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        from isocline_infer.memory.paged_cache import PagedKVCache
        from isocline_infer.models.paged_attention import prepare_decode_batch,paged_attention_reference
        from isocline_infer.models.native_decode import decode_attention
        torch.manual_seed(92)
        cfg=SimpleNamespace(num_hidden_layers=1,num_key_value_heads=2,head_dim=64)
        with torch.inference_mode(),patch.dict("os.environ",{"ISOCLINE_INFER_ATTENTION_PRECISION":"legacy"}):
            cache=PagedKVCache(cfg,num_blocks=128,block_size=16,device="cuda",dtype=torch.float16)
            cache.keys.normal_(0,.5)
            cache.values.normal_(0,.5)
            for lengths in ([1024]*64+[1008]*64,[512]*128+[496]*128,
                            [1024]*65+[32]*10+[17]*10):
                b=self.make_batch(torch,lengths,"cuda")
                q=torch.randn(1,len(lengths),14,64,device="cuda",dtype=torch.float16).transpose(1,2)
                self.assertIsNone(prepare_decode_batch(b))
                metadata=prepare_decode_batch(b,chunked=True)
                self.assertIsInstance(metadata,DecodeChunks)
                expected=torch.cat([paged_attention_reference(q[:,:,i:i+1],cache,0,s.read_slots)
                                    for i,s in enumerate(b.segments)],dim=2)
                actual=decode_attention(q,cache,0,metadata)
                self.assertTrue(torch.isfinite(actual).all().item())
                diff=(expected.float()-actual.float())
                ratio=(diff.square().mean().sqrt()/expected.float().square().mean().sqrt()).item()
                self.assertLessEqual(ratio,.003)
                self.assertLessEqual(diff.abs().max().item(),.01)

    def test_probe_gate(self):
        import torch
        from benchmarks.run_linux_scaling_preflight import compare_probes
        r={"logits":torch.tensor([[1.,2.,3.]]),"greedy":[torch.tensor([2])]}
        self.assertTrue(compare_probes(torch,r,r)["passed"])
        c={**r,"greedy":[torch.tensor([1])]}
        self.assertFalse(compare_probes(torch,r,c)["passed"])
        c={**r,"logits":torch.tensor([[1.,3.,2.]])}
        self.assertFalse(compare_probes(torch,r,c)["passed"])


if __name__=="__main__":
    unittest.main()
