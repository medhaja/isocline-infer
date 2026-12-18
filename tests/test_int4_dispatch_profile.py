import json
import unittest
import tempfile
from pathlib import Path
from isocline_infer.kernels.int4_dispatch_profile import (
    SHAPES, ROWS, SPLITS, CANDIDATES, FOOTER, build_profile, DispatchProfile,
    verify_tests, choose, read_log,
)

PASSED="===================== 329 passed in 15.49s ====================="

def synthetic():
    metadata=dict(gpu="RTX test",torch="2.15.0+cu132",sm_count=30,group_size=64,
                  ops=8,replays=100,repeats=5,requested_splits=list(SPLITS))
    names=("fp16","int4_reference","v3_auto",*CANDIDATES)
    header="K,N,M,"+",".join(c+"_us" for c in names)
    data=[]
    for k,n in SHAPES:
        for m in ROWS:
            times={c:20 for c in names}
            times["v1"]=10
            times["v3_s8"]=5 if m==4 else 9.8
            data.append(f"{k},{n},{m},"+",".join(str(times[c]) for c in names))
    return "\n".join([json.dumps(metadata),header,*data,FOOTER])

class TestDispatchProfile(unittest.TestCase):
    def test_profile_select(self):
        data=build_profile(synthetic(),PASSED)
        profile=DispatchProfile.from_dict(data)
        self.assertEqual(len(profile.entries),28)
        for args, expected in [
            ((896,896,4,64,True),"v3_s8"),
            ((896,896,1,64,True),"v1"),
            ((896,896,3,64,True),"v1"),
            ((896,896,4,32,True),"v1"),
            ((896,896,4,64,False),"v1")]:
            self.assertEqual(profile.select(*args),expected)

    def test_device_validation(self):
        p=DispatchProfile.from_dict(build_profile(synthetic(),PASSED))
        p.validate_device("RTX test","2.15.0+cu132",30)
        for args in (("other","2.15.0+cu132",30),("RTX test","other",30),("RTX test","2.15.0+cu132",28)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                p.validate_device(*args)

    def test_bad_summary(self):
        for bad in ["328 passed","329 passed, 1 failed","329 passed, 1 skipped","329 passed, 1 error"]:
            with self.subTest(bad=bad),self.assertRaises(ValueError):
                verify_tests(f"=== {bad} in 3.00s ===")

    def test_incomplete_benchmark(self):
        for kind in ["missing_footer","missing_row","duplicate","nan","zero","missing_metadata"]:
            lines=synthetic().splitlines()
            if kind=="missing_footer": lines.pop()
            elif kind=="missing_row": lines.pop(2)
            elif kind=="duplicate": lines.insert(2,lines[2])
            elif kind=="nan": lines[2]=lines[2].replace(",20,",",nan,",1)
            elif kind=="zero": lines[2]=lines[2].replace(",20,",",0,",1)
            else: lines.pop(0)
            with self.subTest(kind=kind),self.assertRaises(ValueError):
                build_profile("\n".join(lines),PASSED)

    def test_log_encoding(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/"test.log"
            for encoding in ["utf-8","utf-8-sig","utf-16"]:
                with self.subTest(encoding=encoding):
                    path.write_text(PASSED,encoding=encoding)
                    verify_tests(read_log(path))

    def test_tie_policy(self):
        self.assertEqual(choose({"v1":10,"v2":9.9,"v3_s8":9.8}),"v1")
        self.assertEqual(choose({"v1":10,"v2":9.9,"v3_s8":8}),"v3_s8")
        self.assertEqual(choose({"v3_s4":5.1,"v3_s8":5}),"v3_s4")
        self.assertEqual(choose({"v1":10,"v2":9.9},0),"v2")

    def test_bad_profile(self):
        d=build_profile(synthetic(),PASSED)
        d["entries"][0]["backend"]="unknown"
        with self.assertRaises(ValueError):
            DispatchProfile.from_dict(d)

if __name__=="__main__":
    unittest.main()
