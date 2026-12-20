from pathlib import Path
import unittest
from benchmarks.profile_linux_smooth_w8a8 import teacher_inputs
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
