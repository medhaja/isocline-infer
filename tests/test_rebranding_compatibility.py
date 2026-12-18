"""Host-only checks of the checkpoint and environment migration boundary."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from isocline_infer.checkpoint_format import (
    DEFAULT_ROOT, ENV_PREFIX, FORMAT, LEGACY_ENV_PREFIX, LEGACY_FORMAT,
    LEGACY_MANIFEST, LEGACY_ROOT, LEGACY_WEIGHTS, MANIFEST, WEIGHTS,
    checkpoint_files, read_checkpoint_metadata, resolve_checkpoint_path,
)
from run_isocline_infer_v2 import clean_environment, plan


class TestRebrandingCompatibility(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def checkpoint(self, path, legacy=False):
        path.mkdir(parents=True, exist_ok=True)
        manifest = path / (LEGACY_MANIFEST if legacy else MANIFEST)
        weights = path / (LEGACY_WEIGHTS if legacy else WEIGHTS)
        manifest.write_text(json.dumps(dict(
            format=LEGACY_FORMAT if legacy else FORMAT,
            mode="gptq_block", group_size=64)), encoding="utf-8")
        weights.write_bytes(b"test tensor bytes")
        return manifest, weights

    def test_modern_checkpoint(self):
        manifest, weights = self.checkpoint(self.root)
        self.assertEqual(checkpoint_files(self.root), (manifest, weights))
        self.assertEqual(read_checkpoint_metadata(self.root)[0]["format"], FORMAT)

    def test_legacy_read_is_nonmutating(self):
        manifest, weights = self.checkpoint(self.root, legacy=True)
        before = (manifest.read_bytes(), weights.read_bytes())
        data, resolved = read_checkpoint_metadata(self.root)
        self.assertEqual(data["format"], FORMAT)
        self.assertEqual(resolved, weights)
        self.assertEqual(before, (manifest.read_bytes(), weights.read_bytes()))
        self.assertFalse((self.root / MANIFEST).exists())

    def test_legacy_default_root_fallback(self):
        old = self.root / LEGACY_ROOT / "gptq_block"
        self.checkpoint(old, legacy=True)
        new = self.root / DEFAULT_ROOT / "gptq_block"
        self.assertEqual(resolve_checkpoint_path(new), old)
        self.assertEqual(resolve_checkpoint_path(new.parent), old.parent)
        self.checkpoint(new)
        self.assertEqual(resolve_checkpoint_path(new), new)

    def test_incomplete_layout(self):
        (self.root / MANIFEST).touch()
        with self.assertRaises(FileNotFoundError):
            checkpoint_files(self.root)

    def test_ambiguous_layout(self):
        self.checkpoint(self.root)
        self.checkpoint(self.root, legacy=True)
        with self.assertRaises(ValueError):
            checkpoint_files(self.root)

    def test_mixed_layout(self):
        (self.root / MANIFEST).touch()
        (self.root / LEGACY_WEIGHTS).touch()
        with self.assertRaises(ValueError):
            checkpoint_files(self.root)

    def test_wrong_format(self):
        manifest, _ = self.checkpoint(self.root)
        manifest.write_text(json.dumps(dict(format=LEGACY_FORMAT)))
        with self.assertRaises(ValueError):
            read_checkpoint_metadata(self.root)

    def test_stale_env_removed(self):
        new = ENV_PREFIX + "WEIGHT_QUANTIZATION"
        old = LEGACY_ENV_PREFIX + "WEIGHT_QUANTIZATION"
        result = clean_environment({"PATH": "ok", old: "stale",
                                    new.lower(): "stale"}, {new: "fp16"})
        self.assertEqual(result, {"PATH": "ok", new: "fp16"})

    def test_legacy_checkpoint_launcher(self):
        model = self.root / "model"
        model.mkdir()
        (model / "config.json").write_text(json.dumps(dict(
            model_type="qwen2", num_hidden_layers=24, hidden_size=896,
            num_attention_heads=14, num_key_value_heads=2, intermediate_size=4864)))
        dispatch = self.root / "dispatch.json"
        dispatch.write_text(json.dumps(dict(
            schema=1, group_size=64, sm_count=30,
            gpu="NVIDIA GeForce RTX 3060 Laptop GPU", entries=[{}])))
        old = self.root / LEGACY_ROOT / "gptq_block"
        self.checkpoint(old, legacy=True)
        result = plan("small-gptq", model, dispatch,
                      self.root / DEFAULT_ROOT / "gptq_block")
        self.assertEqual(result["environment"][ENV_PREFIX + "QUANTIZED_CHECKPOINT"],
                         str(old.resolve()))


if __name__ == "__main__":
    unittest.main()
