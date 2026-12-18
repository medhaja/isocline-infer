"""Generate an audited, exact-shape dispatch profile from validated V3 logs."""
import argparse
import json
from pathlib import Path
from isocline_infer.kernels.int4_dispatch_profile import build_profile, read_log

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--tests",required=True)
    p.add_argument("--benchmark",required=True)
    p.add_argument("--output",required=True)
    p.add_argument("--margin",type=float,default=.05)
    a=p.parse_args()
    profile=build_profile(read_log(a.benchmark),read_log(a.tests),a.margin)
    with Path(a.output).open("x",encoding="utf-8") as f:
        json.dump(profile,f,indent=2)
        f.write("\n")
    print("K,N,M,bias,backend,selected_us,fp16_us,fp16_over_selected")
    for r in profile["entries"]:
        print(f'{r["k"]},{r["n"]},{r["m"]},{r["bias"]},{r["backend"]},'
              f'{r["selected_us"]:.3f},{r["fp16_us"]:.3f},{r["fp16_us"]/r["selected_us"]:.3f}')
    print(f'Wrote {a.output}')

if __name__=="__main__":
    main()
