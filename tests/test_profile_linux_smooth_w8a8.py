from pathlib import Path
import unittest
from benchmarks.profile_linux_smooth_w8a8 import teacher_inputs, load_profile_model
from benchmarks.benchmark_cross_engine import digest


class ProfileInputs(unittest.TestCase):
    def test_teacher_validation(self):
        model=Path("/tmp/model")
        trial={"id":"c32"}
        manifest={"cases":[trial]}
        prompts=[[1]*128 for _ in range(32)]
        teacher=[[2]*32 for _ in range(32)]
        meta=dict(complete=True,smooth=True,workload_sha256=digest(manifest),case="c32",
                  prompt_ids_sha256=digest(prompts),model=str(model),
                  results={"smooth_combined":{"numerical_gate":True}})
        args=(meta,manifest,trial,prompts,teacher,model,100)
        self.assertEqual(teacher_inputs(*args),teacher)
        for change in (dict(complete=False),dict(prompt_ids_sha256="bad"),dict(case="other")):
            with self.assertRaises(ValueError):
                teacher_inputs({**meta,**change},*args[1:])
        for bad in (teacher[:-1],[[100]*32]*32,[[True]*32]*32):
            with self.assertRaises(ValueError):
                teacher_inputs(*args[:4],bad,*args[5:])

    def test_profile_load_tracks_weight_versions(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch unavailable")
        def fake_loader(path, *, weight_quantization):
            self.assertEqual(weight_quantization, "fp16")
            self.assertFalse(torch.is_inference_mode_enabled())
            self.assertFalse(torch.is_grad_enabled())
            return torch.nn.Linear(4, 4, bias=False).requires_grad_(False)
        with torch.inference_mode():
            model=load_profile_model(torch,fake_loader,Path("/tmp/model"))
            self.assertTrue(torch.is_inference_mode_enabled())
            self.assertFalse(model.training)
            self.assertFalse(torch.is_inference(model.weight))
        before=model.weight._version
        with torch.no_grad():
            model.weight.add_(1)
        self.assertEqual(model.weight._version,before+1)
