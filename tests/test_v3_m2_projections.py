import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from io import StringIO

from benchmarks.benchmark_v3_m2_projections import (
    CAPTURES, SHAPES, case_id, cases, main, seed_for, timing_summary,
    validate_geometry, write,
)


class TestM2(unittest.TestCase):
    def test_case_matrix(self):
        self.assertEqual(len(cases()), 32)
        self.assertEqual(len(set(cases())), 32)
        self.assertEqual(len({case_id(c) for c in cases()}), 32)
        self.assertEqual(SHAPES["q"].k, SHAPES["o"].k)
        self.assertNotEqual(SHAPES["q"].bias, SHAPES["o"].bias)
        self.assertEqual([c for c in cases() if c[0] == "lm_head"],
                         [("lm_head", 1, "fp16"), ("lm_head", 4, "fp16")])

    def test_counter_selection(self):
        self.assertEqual(len(set(CAPTURES)), 12)
        self.assertTrue(set(CAPTURES) <= set(cases()))

    def test_invalid_case(self):
        with self.assertRaises(ValueError):
            case_id(("lm_head", 1, "adaptive"))

    def test_seed_stability(self):
        self.assertEqual(seed_for("q", 1), seed_for("q", 1))
        self.assertNotEqual(seed_for("q", 1), seed_for("q", 4))

    def test_timing(self):
        self.assertEqual(timing_summary([4, 1, 2])["median_us"], 2)
        for invalid in ([], [0], [-1], [float("nan")], [float("inf")]):
            with self.assertRaises(ValueError):
                timing_summary(invalid)

    def test_geometry(self):
        config = dict(model_type="qwen2", hidden_size=896, num_attention_heads=14,
                      num_key_value_heads=2, num_hidden_layers=24,
                      intermediate_size=4864, vocab_size=151936)
        validate_geometry(config)
        for key in config:
            with self.assertRaises(ValueError):
                validate_geometry({**config, key: None})

    def test_write_new_only(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "summary.json"
            write(path, {"complete": True})
            self.assertEqual(json.loads(path.read_text()), {"complete": True})
            with self.assertRaises(FileExistsError):
                write(path, {})

    def test_list_captures(self):
        with patch("sys.stdout", new_callable=StringIO) as buffer:
            main(["--mode", "list-captures"])
        self.assertEqual(len(json.loads(buffer.getvalue())), len(CAPTURES))


if __name__ == "__main__":
    unittest.main()
