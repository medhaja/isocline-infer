"""Rebuild the M2 overlay from a successful M1 measurement on this device."""
import argparse
import json
from pathlib import Path
from isocline_infer.kernels.int4_dispatch_profile import read_log
from isocline_infer.kernels.int4_tiled_profile import build_overlay,read_json

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--benchmark",required=True)
    p.add_argument("--tests",required=True)
    p.add_argument("--base",default="int4_dispatch_sm86_g64.json")
    p.add_argument("--output",default="int4_tiled_sm86_g64_m2.json")
    a=p.parse_args()
    data=build_overlay(read_log(a.benchmark),read_log(a.tests),read_json(a.base))
    Path(a.output).write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(f"Selected {len(data['routes'])} exact measured Tensor Core routes: {a.output}")

if __name__=="__main__":main()
