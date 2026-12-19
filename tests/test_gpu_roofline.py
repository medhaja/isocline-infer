import unittest
from benchmarks.run_gpu_roofline import geometry, cost, peak

CONFIG=dict(hidden_size=896,num_attention_heads=14,num_key_value_heads=2,
            intermediate_size=4864,num_hidden_layers=24,vocab_size=151936)

class RooflineMath(unittest.TestCase):
    def test_geometry(self):
        self.assertEqual(geometry(CONFIG),dict(hidden=896,kv=128,
                         intermediate=4864,layers=24,vocab=151936))
    def test_qwen_math(self):
        c=cost(geometry(CONFIG))
        self.assertEqual(c["backbone_macs_per_position"],357826560)
        self.assertEqual(c["head_macs_per_output"],136134656)
        self.assertEqual(c["projection_flops_per_output"],3828170752)
        self.assertEqual(c["fp16_linear_weight_bytes"],987922432)
    def test_first_token_from_prefill(self):
        c=cost(geometry(CONFIG),128,1)
        self.assertEqual(c["projection_flops_per_output"],
                         2*(128*c["backbone_macs_per_position"]+c["head_macs_per_output"]))
    def test_peak(self):
        self.assertEqual(peak(30,1703),52.31616e12)
        self.assertAlmostEqual(peak(30,1703)/cost(geometry(CONFIG))["projection_flops_per_output"],
                               13666.098873115261)
    def test_invalid(self):
        with self.assertRaises(ValueError): cost(geometry(CONFIG),0,32)
        with self.assertRaises(ValueError): peak(0,1703)
        with self.assertRaises(ValueError): geometry(dict(CONFIG,head_dim=32))
