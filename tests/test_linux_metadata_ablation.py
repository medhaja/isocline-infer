import unittest

from benchmarks.run_linux_metadata_ablation import command, overrides, verify_activation


class MetadataAblationTests(unittest.TestCase):
    def test_single_flag(self):
        a,b=overrides("reference_before"),overrides("packed_metadata")
        self.assertEqual(b,{**a,"ISOCLINE_INFER_PACKED_BATCH_METADATA":"1"})
        self.assertEqual(overrides("reference_after"),a)
        self.assertEqual(overrides("packed_metadata",True),{**b,
            "ISOCLINE_INFER_PROFILE":"1","ISOCLINE_INFER_GRAPH_PROFILE":"1"})
        self.assertNotIn("--profile-host",command("packed_metadata","/model",8011))
        self.assertIn("--profile-host",command("packed_metadata","/model",8011,True))

    def test_verify_activation(self):
        m=dict(scheduler=dict(iterations=10,kv={}))
        self.assertIsNone(verify_activation("reference_before",m))
        with self.assertRaises(RuntimeError):
            verify_activation("packed_metadata",m)
        m["scheduler"]["kv"]["packed_batch_metadata"]=dict(builds=10,int64_values=100)
        self.assertEqual(verify_activation("packed_metadata",m)["builds"],10)
        with self.assertRaises(RuntimeError):
            verify_activation("reference_after",m)
        m["scheduler"]["kv"]["packed_batch_metadata"]["builds"]=9
        with self.assertRaises(RuntimeError):
            verify_activation("packed_metadata",m)
