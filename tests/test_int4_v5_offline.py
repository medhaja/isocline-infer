"""Runs without PyTorch or CUDA."""
import unittest
from types import SimpleNamespace
from isocline_infer.models.int4_model_policy import select_model_backend
from apply_int4_native_v5 import transform


class TestModelDispatchPolicy(unittest.TestCase):
    def setUp(self):
        self.profile=SimpleNamespace(group_size=64,entries={
            (896,896,1,True):"v1",(896,896,4,True):"v3_s8",
            (896,4864,32,False):"v2"})
    def test_exact_profile(self):
        for key,choice in self.profile.entries.items():
            k,n,m,b=key
            self.assertEqual(select_model_backend(self.profile,k,n,m,64,b),choice)
    def test_unprofiled(self):
        for m,choice in ((0,"v1"),(1,"v1"),(2,"v1"),(3,"v3_auto"),
                         (8,"v3_auto"),(64,"v3_auto"),(65,"v2"),(256,"v2")):
            with self.subTest(m=m):
                self.assertEqual(select_model_backend(self.profile,896,896,m,64,False),choice)
    def test_misaligned(self):
        self.assertEqual(select_model_backend(self.profile,896,896,4,64,True,False),"v1")
    def test_group_mismatch(self):
        with self.assertRaises(ValueError):
            select_model_backend(self.profile,896,896,4,32,True)


class TestInstall(unittest.TestCase):
    CLEAN = '''import os
from pathlib import Path
def load_model(model_path,device="cuda",dtype=None,weight_quantization=None):
    model_path = Path(model_path)
    # ISOCLINE_INFER_INT4_REFERENCE_V1
    if weight_quantization == "int4":
        group_size = int(os.environ.get("ISOCLINE_INFER_INT4_GROUP_SIZE", "128"))
        report = quantize_model_int4(model, group_size)
        print(f"Weight quantization: INT4 reference (group_size={group_size})")
    return model
'''
    def test_patch_idempotent(self):
        updated=transform(self.CLEAN)
        self.assertIn("prepare_int4_backend(device, dtype, group_size)",updated)
        self.assertIn("enable_native_model_int4(model, int4_dispatch)",updated)
        self.assertEqual(updated,transform(updated))
    def test_reject_mismatched_anchors(self):
        with self.assertRaises(RuntimeError):
            transform(self.CLEAN.replace("model_path = Path(model_path)","model_path = model_path"))
    def test_reject_unpatched_loader(self):
        with self.assertRaises(RuntimeError):
            transform(self.CLEAN.replace("# ISOCLINE_INFER_INT4_REFERENCE_V1",""))


if __name__=="__main__":
    unittest.main()
