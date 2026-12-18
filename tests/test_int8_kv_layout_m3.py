import unittest
from isocline_infer.memory.int8_kv_layout import Int8KVLayout

class TestLayout(unittest.TestCase):
    def test_qwen(self):
        x=Int8KVLayout(24,1024,16,2,64)
        self.assertEqual(x.fp16_bytes//2**20,192)
        self.assertEqual(x.int8_bytes//2**20,102)
        self.assertEqual(x.int8_bytes_per_token,6528)
        self.assertEqual(x.fp16_bytes_per_token,12288)
    def test_scratch(self):
        x=Int8KVLayout(24,1024,16,2,64,33)
        self.assertEqual(x.physical_blocks,1027)
        self.assertEqual(x.physical_slots,16432)
        self.assertEqual(x.scale_shape,(24,1027,16,2))
        self.assertEqual(x.data_shape,(24,1027,16,2,64))
    def test_validation(self):
        for args in ((0,1,16,2,64),(1,0,16,2,64),(1,1,0,2,64),(1,1,16,2,0),(1,1,16,2,64,-1),(True,1,16,2,64)):
            with self.subTest(args=args),self.assertRaises(ValueError):Int8KVLayout(*args)
if __name__=="__main__":unittest.main()
