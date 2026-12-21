"""Bounded high-concurrency graph policy, dense updates, and aligned chunks."""
import importlib.util
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from isocline_infer.models.chunked_decode import aligned_width,ranges,CAP


class AlignedPolicy(unittest.TestCase):
    def test_odd_width_guard(self):
        for n,length in ((128,1013),(256,501)):
            chunks=ranges([length]*n,alignment=16)
            self.assertEqual(len(chunks),2)
            for a,b in chunks:
                self.assertLessEqual((b-a)*aligned_width(length,16),CAP)
        self.assertIsNone(ranges([1,65536],alignment=16))
        with self.assertRaises(ValueError):
            ranges([100],alignment=3)


@unittest.skipUnless(importlib.util.find_spec("torch"),"PyTorch unavailable")
class GraphPolicy(unittest.TestCase):
    def test_classifier(self):
        from isocline_infer.engine.batched_graph import classify_graph
        def batch(n,width,ragged=False):
            segments=[SimpleNamespace(query_length=1,past_length=width-1-(ragged and i==0),
                        start=i,read_slots=SimpleNamespace(numel=lambda w=width-(ragged and i==0):w))
                      for i in range(n)]
            return SimpleNamespace(segments=segments,num_tokens=n)
        for n,width in ((64,512),(128,512),(256,256)):
            self.assertIsNone(classify_graph(batch(n,width))[0])
            self.assertEqual(classify_graph(batch(n,width),high_concurrency=True)[0],(n,width))
        for n,width in ((128,1024),(256,512),(63,256)):
            self.assertIsNone(classify_graph(batch(n,width),high_concurrency=True)[0])
        self.assertIsNone(classify_graph(batch(64,256,True),high_concurrency=True)[0])

    def test_dense_slot_update(self):
        import torch
        from isocline_infer.engine.batch import PackedBatch,BatchSegment
        from isocline_infer.engine.batched_graph import prepare_slots,GraphEntry,update_static_metadata
        def batch(length,offset):
            n=64
            dense=torch.arange(n*length,dtype=torch.long).reshape(n,length)+offset
            vals=torch.arange(n,dtype=torch.long)
            return PackedBatch(vals[None,:],vals+length, dense[:,-1].contiguous(),
                               vals.clone(),[BatchSegment(str(i),i,i+1,length-1,dense[i])
                               for i in range(n)],dense_decode_slots=dense)
        a=batch(61,0)
        slots,valid=prepare_slots(a,64)
        static=PackedBatch(a.input_ids.clone(),a.positions.clone(),a.write_slots.clone(),
                           a.last_indices.clone(),[])
        entry=GraphEntry(static,slots.clone(),valid.clone(),
                         columns=torch.arange(64),row_indices=torch.arange(64))
        for length in (62,63,64,60):
            b=batch(length,123)
            expect,mask=prepare_slots(b,64)
            self.assertFalse(update_static_metadata(entry,b,None))
            self.assertTrue(torch.equal(entry.slots,expect))
            self.assertTrue(torch.equal(entry.valid,mask))
            self.assertTrue(torch.equal(entry.batch.write_slots,b.write_slots))
            self.assertTrue(torch.equal(entry.batch.input_ids,b.input_ids))

    def test_aligned_metadata(self):
        import torch
        from isocline_infer.engine.batch import BatchSegment
        from isocline_infer.models.paged_attention import prepare_decode_batch
        from isocline_infer.models.chunked_decode import DecodeChunks
        n,width=128,1013
        batch=SimpleNamespace(num_tokens=n,segments=[
            BatchSegment(str(i),i,i+1,width-1,torch.arange(width)+i*width) for i in range(n)])
        result=prepare_decode_batch(batch,chunked=True,chunk_alignment=16)
        self.assertIsInstance(result,DecodeChunks)
        for a,b,slots,valid in result.entries:
            self.assertEqual(valid.shape,(b-a,1024))
            self.assertTrue(valid[:,:width].all())
            self.assertFalse(valid[:,width:].any())
            dense=slots.view(b-a,1024)
            for j in range(b-a):
                self.assertTrue(torch.equal(dense[j,:width],batch.segments[a+j].read_slots))
                self.assertTrue((dense[j,width:]==dense[j,0]).all())

    def test_actual_high_graph_replay(self):
        import torch
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        from isocline_infer.config import ModelConfig
        from isocline_infer.engine.batch import BatchItem
        from isocline_infer.engine.batch_executor import BatchedModelExecutor
        from isocline_infer.models.qwen import QwenForCausalLM
        flags={"ISOCLINE_INFER_"+k:v for k,v in {
            "BATCHED_GRAPH":"1","PADDED_GRAPH":"0","VECTORIZED_DECODE":"1",
            "HIGH_CONCURRENCY_GRAPH":"1","MAX_DECODE_GRAPHS":"4",
            "REUSE_GRAPH_METADATA":"1","PACKED_BATCH_METADATA":"1",
            "FUSED_GRAPH_METADATA":"0","COMPACT_DECODE_METADATA":"1",
            "KV_CACHE_DTYPE":"fp16","ATTENTION_PRECISION":"legacy",
            "EXPERIMENTAL_DECODE":"off"}.items()}
        with torch.inference_mode(),patch.dict("os.environ",flags):
            torch.manual_seed(123)
            cfg=ModelConfig(vocab_size=256,hidden_size=64,intermediate_size=128,
                            num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,
                            max_position_embeddings=512)
            model=QwenForCausalLM(cfg).cuda().half().eval()
            ex=BatchedModelExecutor(model,num_blocks=256,block_size=16)
            states=[ex.create_request(str(i)) for i in range(64)]
            try:
                for s in states:
                    ex.cache.reserve(s,63)
                    ex.cache.commit(s,63)
                    ex.cache.reserve(s,1)
                ex.cache.keys.uniform_(-.25,.25)
                ex.cache.values.uniform_(-.25,.25)
                saved=None
                for step in range(3):
                    items=[BatchItem(s,[(i+step)%256],is_decode=True) for i,s in enumerate(states)]
                    batch=ex.build_batch(items)
                    self.assertIsNotNone(batch.dense_decode_slots)
                    ref=model.forward_batch(batch,ex.cache)
                    out=ex.decode_graphs.try_forward(batch)
                    torch.cuda.synchronize()
                    self.assertTrue(torch.equal(ref,out))
                    if saved is not None:
                        self.assertTrue(torch.equal(*saved))
                    saved=(out,out.clone())
                self.assertEqual(ex.decode_graphs.captures,1)
                self.assertEqual(ex.decode_graphs.replays,3)
                self.assertEqual(ex.decode_graphs.metadata_reuse_updates,2)
            finally:
                for s in states:
                    ex.release_request(s)
                ex.cache.allocator.check_invariants()


if __name__=="__main__":
    unittest.main()
