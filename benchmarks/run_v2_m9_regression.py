"""Run the entire Isocline Infer test directory with default feature flags."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import xml.etree.ElementTree as ET


def parse_junit(path):
    root=ET.parse(path).getroot()
    suites=[root] if root.tag=="testsuite" else root.findall("./testsuite")
    if not suites:raise ValueError("JUnit has no test suites")
    totals={k:sum(int(s.get(k,"0")) for s in suites) for k in ("tests","failures","errors","skipped")}
    counted=totals["tests"]-totals["failures"]-totals["errors"]-totals["skipped"]
    if counted<0:raise ValueError("Inconsistent JUnit totals")
    skips=[]
    for case in root.iter("testcase"):
        skip=case.find("skipped")
        if skip is not None:
            skips.append(dict(test=case.get("classname","")+"::"+case.get("name",""),
                              reason=skip.get("message") or skip.text or "unspecified"))
    return dict(**totals,passed_junit=counted,skip_details=skips)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--junit",default="v2_m9_regression.xml")
    p.add_argument("--output",default="v2_m9_regression_summary.json")
    a=p.parse_args()
    junit=Path(a.junit).resolve()
    if junit.exists():
        # A failed test run must not accidentally parse a previous report.
        junit.unlink()
    env={k:v for k,v in os.environ.items() if not k.startswith("ISOCLINE_INFER_")}
    env.pop("CUDA_LAUNCH_BLOCKING",None)
    env.update(PYTHONUTF8="1",PYTHONIOENCODING="utf-8")
    cmd=[sys.executable,"-m","pytest","tests","-q","-ra",f"--junitxml={junit}"]
    start=time.perf_counter()
    rc=subprocess.run(cmd,env=env).returncode
    totals=parse_junit(junit) if junit.is_file() else None
    result=dict(schema=1,command=cmd,returncode=rc,seconds=time.perf_counter()-start,
                all_tests_passed=bool(rc==0 and totals and totals["tests"]>0 and
                    totals["failures"]==totals["errors"]==0),
                junit=totals,notes="JUnit totals may count subtests differently from pytest console.")
    Path(a.output).write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf-8")
    print(json.dumps(result,indent=2),flush=True)
    if not result["all_tests_passed"]:raise SystemExit(rc or 1)


if __name__=="__main__":main()
