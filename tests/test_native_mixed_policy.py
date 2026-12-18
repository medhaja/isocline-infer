import unittest
from isocline_infer.models.native_mixed_policy import policy_for,projection_counts
from apply_native_mixed_v7 import transform

class TestPolicy(unittest.TestCase):
    def test_counts(self):
        for name,want in (("down8",{"fp16":0,"int8":24,"int4":144}),
                          ("quality550",{"fp16":0,"int8":72,"int4":96}),
                          ("downfp16",{"fp16":24,"int8":0,"int4":144})):
            self.assertEqual(projection_counts(policy_for(name),24),want)
    def test_invalid(self):
        with self.assertRaises(ValueError):policy_for("unknown")
        with self.assertRaises(ValueError):projection_counts({},24)
    def test_fresh_policy(self):
        p=policy_for("quality550");p.clear()
        self.assertEqual(len(policy_for("quality550")),7)
    def test_installer_anchors(self):
        src='''import os
from pathlib import Path
def load_model(model_path,weight_quantization,device,dtype):
    if weight_quantization not in ("fp16", "int8", "int4"):
        raise ValueError("expected fp16, int8 or int4")
    # ISOCLINE_INFER_INT4_NATIVE_V5
    model_path = Path(model_path)
    return model
'''
        updated=transform(src)
        self.assertEqual(transform(updated),updated)
        self.assertIn("prepare_native_mixed(device, dtype)",updated)
        with self.assertRaises(RuntimeError):transform(src.replace("# ISOCLINE_INFER_INT4_NATIVE_V5",""))
if __name__=="__main__":unittest.main()
