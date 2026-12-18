"""Host-only tests for the opt-in release profiles and evidence."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

from run_isocline_infer_v2 import PROFILES, GEOMETRY, clean_environment, plan, validate_geometry

def fixture(size):
    layers,hidden,heads,kv,_=GEOMETRY[size]
    return dict(model_type="qwen2",num_hidden_layers=layers,hidden_size=hidden,
                num_attention_heads=heads,num_key_value_heads=kv,intermediate_size=4864)

class TestReleaseProfiles(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
        self.dispatch=self.root/"dispatch.json"
        self.dispatch.write_text(json.dumps(dict(schema=1,group_size=64,sm_count=30,
             gpu="NVIDIA GeForce RTX 3060 Laptop GPU",entries=[{}])))
        self.checkpoint=self.root/"packed";self.checkpoint.mkdir()
        (self.checkpoint/"isocline_infer_checkpoint.json").write_text(json.dumps(
             dict(format="isocline-infer-packed-v1",mode="gptq_block",group_size=64)))
        (self.checkpoint/"isocline_infer.safetensors").touch()
    def tearDown(self):self.tmp.cleanup()
    def make(self,p):
        model=self.root/PROFILES[p][0];model.mkdir(exist_ok=True)
        (model/"config.json").write_text(json.dumps(fixture(PROFILES[p][0])))
        return plan(p,model,self.dispatch,self.checkpoint,8010)
    def test_all_profiles(self):
        for profile in PROFILES:
            with self.subTest(profile=profile):
                p=self.make(profile);e=p["environment"];c=p["config"]
                self.assertEqual(c["host"],"127.0.0.1")
                self.assertEqual(c["port"],8010)
                self.assertEqual(e["ISOCLINE_INFER_NATIVE_PAGED_ATTENTION_D128"],"0")
                self.assertEqual(e["ISOCLINE_INFER_PREFILL_ATTENTION"],"reference")
                self.assertNotEqual(e["ISOCLINE_INFER_KV_CACHE_DTYPE"],"int8_g32")
    def test_serial_medium(self):
        p=self.make("medium-int4")
        self.assertEqual(p["config"]["max_running_requests"],1)
        self.assertEqual(p["environment"]["ISOCLINE_INFER_ATTENTION_PRECISION"],"fp32")
        self.assertEqual(p["environment"]["ISOCLINE_INFER_GRAPH_MAX_CONTEXT"],"512")
    def test_large_budget(self):
        p=self.make("large-int4");c=p["config"]
        self.assertLessEqual(c["max_running_requests"]*((c["max_prompt_tokens"]+c["max_output_tokens"]+15)//16),
                             c["num_blocks"])
        self.assertEqual(p["environment"]["ISOCLINE_INFER_GRAPH_MAX_CONTEXT"],"2048")
    def test_mixed_native(self):
        e=self.make("small-mixed-kv")["environment"]
        self.assertEqual((e["ISOCLINE_INFER_KV_CACHE_DTYPE"],e["ISOCLINE_INFER_MIXED_KV_DECODE"]),("k8g8_v4a16","native"))
        self.assertEqual(e["ISOCLINE_INFER_NATIVE_RMSNORM"],"1")
    def test_no_stale_env(self):
        e=clean_environment(dict(PATH="ok",ISOCLINE_INFER_WEIGHT_QUANTIZATION="bad",
            isocline_infer_quantized_checkpoint="stale",CUDA_LAUNCH_BLOCKING="1"),{"ISOCLINE_INFER_KV_CACHE_DTYPE":"fp16"})
        self.assertEqual(e,dict(PATH="ok",ISOCLINE_INFER_KV_CACHE_DTYPE="fp16"))
    def test_wrong_geometry(self):
        with self.assertRaises(ValueError):validate_geometry(fixture("1.5b"),"3b")
    def test_wrong_dispatch(self):
        self.dispatch.write_text("{}")
        with self.assertRaises(ValueError):self.make("small-int4")
    def test_missing_checkpoint(self):
        (self.checkpoint/"isocline_infer.safetensors").unlink()
        with self.assertRaises(ValueError):self.make("small-gptq")
    def test_evidence(self):
        path=Path(__file__).resolve().parents[1]/"docs/isocline_infer_v2/verify_release_evidence.py"
        spec=importlib.util.spec_from_file_location("verify_v2_evidence",path)
        mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
        self.assertTrue(mod.verify()["complete"])

if __name__=="__main__":unittest.main()
