import importlib.util
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from benchmarks.run_linux_dynamic_scheduler import ROPE_PROFILES,profile_settings
from isocline_infer.models.prefill_rope import FLAG,mode_for
from test_extended_prefill import ON,wide_items
from test_packed_batch_metadata_host import Cache


class Host(unittest.TestCase):
    def test_opt_in_no_pure_decode_activation(self):
        prefill=SimpleNamespace(mixed_prefill_metadata=object())
        decode=SimpleNamespace(mixed_prefill_metadata=None)
        for mode in ("off","shared","fused"):
            with patch.dict("os.environ",{FLAG:mode}):
                self.assertEqual(mode_for(prefill),mode)
                self.assertEqual(mode_for(decode),"off")
        with patch.dict("os.environ",{FLAG:"bad"}):
            with self.assertRaises(ValueError):mode_for(prefill)

    def test_matching_best_budget_schedules(self):
        for p in ROPE_PROFILES:
            self.assertEqual(profile_settings(64,p),(2048,512,True))
            self.assertEqual(profile_settings(128,p),(2048,128,True))


@unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("triton"),
                     "PyTorch and Triton required")
class GPU(unittest.TestCase):
    def test_exact_rotation_and_sparse_cache_writes(self):
        import torch
        from isocline_infer.models.rope import RotaryEmbedding,apply_rotary_embedding
        from isocline_infer.kernels.prefill_rope_write import rope_write
        if not torch.cuda.is_available() or torch.cuda.get_device_capability(0)!=(8,6):
            self.skipTest("SM86 required")
        with torch.inference_mode():
            torch.manual_seed(192)
            rope=RotaryEmbedding(64)
            for t in (1,33,512,2048,4096):
                q=torch.randn((1,t,14,64),device="cuda",dtype=torch.float16).transpose(1,2)
                k=torch.randn((1,t,2,64),device="cuda",dtype=torch.float16).transpose(1,2)
                v=torch.randn((1,t,2,64),device="cuda",dtype=torch.float16).transpose(1,2)
                positions=torch.randint(0,512,(1,t),device="cuda")
                c,s=rope(q,positions)
                a,b=apply_rotary_embedding(q,k,c,s)
                cap=(t+15)//16+3
                slots=torch.randperm(cap*16,device="cuda")[:t].contiguous()
                keys=torch.randn((cap,16,2,64),device="cuda",dtype=torch.float16)
                values=torch.randn_like(keys)
                rk=keys.clone();rv=values.clone()
                rk.view(-1,2,64).index_copy_(0,slots,b[0].transpose(0,1))
                rv.view(-1,2,64).index_copy_(0,slots,v[0].transpose(0,1))
                actual=rope_write(q,k,v,c,s,slots,keys,values)
                self.assertTrue(torch.equal(actual,a),f"Q mismatch {t}")
                self.assertTrue(torch.equal(keys,rk),f"K mismatch {t}")
                self.assertTrue(torch.equal(values,rv),f"V mismatch {t}")

    def test_full_attention_exact_for_cold_small_and_direct_prefix(self):
        import torch
        from isocline_infer.engine.packed_metadata import build_packed_batch
        from isocline_infer.models.attention import Attention
        from isocline_infer.models.prefill_rope import prepare
        from isocline_infer.memory.paged_cache import PagedKVCache
        if not torch.cuda.is_available() or torch.cuda.get_device_capability(0)!=(8,6):
            self.skipTest("SM86 required")
        with torch.inference_mode(),patch.dict("os.environ",ON):
            torch.manual_seed(933)
            cfg=SimpleNamespace(num_hidden_layers=1,num_key_value_heads=2,head_dim=64)
            cache=PagedKVCache(cfg,num_blocks=1024,block_size=16,device="cuda",dtype=torch.float16)
            cache.keys.normal_(0,.25);cache.values.normal_(0,.25)
            module=Attention().to(device="cuda",dtype=torch.float16).eval()
            model=SimpleNamespace(layers=[SimpleNamespace(self_attn=module)])
            for n in (0,8,24):
                batch,_=build_packed_batch(Cache(),wide_items(n),"cuda",allow_mixed_block_table=True)
                x=torch.randn((1,batch.num_tokens,896),device="cuda",dtype=torch.float16)*.25
                ref=module.forward_batch(x,cache,0,batch)
                keys=cache.keys.clone();values=cache.values.clone()
                for mode in ("shared","fused"):
                    batch.prefill_rope=prepare(model,batch,x,mode)
                    got=module.forward_batch(x,cache,0,batch)
                    batch.prefill_rope=None
                    self.assertTrue(torch.equal(got,ref),f"Attention mismatch {mode} {n}")
                    self.assertTrue(torch.equal(cache.keys,keys))
                    self.assertTrue(torch.equal(cache.values,values))
