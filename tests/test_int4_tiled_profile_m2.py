"""CPU-only profile and guarded installer tests."""
import copy
from pathlib import Path
import unittest

from isocline_infer.kernels.int4_tiled_profile import read_json,validate_overlay,KEYS
from apply_int4_tiled_m2 import transform,OLD,NEW

ROOT=Path(__file__).resolve().parents[1]
BASE=Path("int4_dispatch_sm86_g64.json")
OVERLAY=ROOT/"int4_tiled_sm86_g64_m2.json"

class TestProfile(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base=read_json(BASE)
        cls.data=read_json(OVERLAY)

    def test_exact_routes(self):
        routes=validate_overlay(self.data,self.base)
        self.assertEqual(len(routes),13)
        self.assertTrue(set(routes)<=KEYS)
        self.assertNotIn((896,4864,1,False),routes)
        self.assertNotIn((896,4864,32,True),routes)
        self.assertNotIn((896,4864,31,False),routes)
        self.assertEqual(routes[896,4864,32,False],("32x32","v2"))

    def reject(self,mutate):
        data=copy.deepcopy(self.data)
        mutate(data)
        with self.assertRaises(ValueError):validate_overlay(data,self.base)

    def test_device(self):
        self.reject(lambda d:d.update(sm_count=31))
        self.reject(lambda d:d.update(capability=[8,9]))

    def test_digest(self):
        base=copy.deepcopy(self.base);base["margin"]=.04
        with self.assertRaises(ValueError):validate_overlay(self.data,base)

    def test_duplicates(self):
        self.reject(lambda d:d["routes"].append(d["routes"][0]))

    def test_route_mutations(self):
        for change in (dict(m=63),dict(tile="64x64"),dict(legacy_backend="v1"),
                       dict(tiled_us=1e9),dict(tiled_us=float("nan")),dict(bias=1)):
            with self.subTest(change=change):
                self.reject(lambda d:d["routes"][0].update(change))

    def test_installer(self):
        source="class ModelInt4Dispatch:\n    pass\ndef prepare():\n"+OLD
        updated=transform(source)
        self.assertIn(NEW,updated)
        self.assertEqual(transform(updated),updated)
        with self.assertRaises(RuntimeError):transform("def unknown():\n    pass\n")

if __name__=="__main__":unittest.main()
