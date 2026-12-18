"""Microbenchmark real NativeInt4Linear baseline versus M2 dispatch."""
import argparse
import json
import math
import torch
from torch import nn
from benchmarks.benchmark_int4_gemm_splitk import measure
from isocline_infer.kernels.int4_tiled_profile import ROWS,SHAPES
from isocline_infer.kernels.int4_dispatch_profile import DispatchProfile
from isocline_infer.models.int4_native_model import ModelInt4Dispatch,NativeInt4Linear
from isocline_infer.models.int4_tiled_dispatch import TiledModelInt4Dispatch
from isocline_infer.models.int4_quantization import Int4Linear

def emit(**r):print(json.dumps(r,allow_nan=False),flush=True)

@torch.no_grad()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profile",default="int4_dispatch_sm86_g64.json")
    p.add_argument("--overlay",default="int4_tiled_sm86_g64_m2.json")
    p.add_argument("--ops",type=int,default=8)
    p.add_argument("--replays",type=int,default=60)
    p.add_argument("--repeats",type=int,default=5)
    a=p.parse_args()
    if min(a.ops,a.replays,a.repeats)<=0:p.error("Positive timing options required")
    prof=DispatchProfile.load(a.profile)
    base=ModelInt4Dispatch(prof,"cuda")
    tiled=TiledModelInt4Dispatch(prof,"cuda",overlay_path=a.overlay,base_profile_path=a.profile)
    torch.manual_seed(812)
    count=wins=selected=0
    for (k,n),bias in SHAPES.items():
        ref=Int4Linear.from_linear(nn.Linear(k,n,bias=bias,device="cuda",dtype=torch.float16),64)
        orig=NativeInt4Linear(ref,base);opt=NativeInt4Linear(ref,tiled)
        for m in ROWS:
            x=torch.randn(m,k,device="cuda",dtype=torch.float16)
            b=base.backend(x,ref.packed_weight,64,ref.bias)
            t=tiled.backend(x,ref.packed_weight,64,ref.bias)
            expected=ref(x)
            torch.testing.assert_close(orig(x),expected,atol=.006,rtol=.005)
            torch.testing.assert_close(opt(x),expected,atol=.006,rtol=.005)
            f={"v1":lambda:orig(x),"m2":lambda:opt(x)}
            order=("v1","m2") if count%2==0 else ("m2","v1")
            times={name:measure(f[name],a.ops,a.replays,a.repeats) for name in order}
            if not all(math.isfinite(v) and v>0 for v in times.values()):raise RuntimeError("Invalid timing")
            ratio=times["v1"]/times["m2"]
            changed=t.startswith("tiled_")
            selected+=changed;wins+=changed and ratio>=1.05;count+=1
            emit(stage="shape",k=k,n=n,m=m,bias=bias,legacy=b,overlay=t,timings_us=times,speedup=ratio)
    if selected!=len(tiled.routes):raise RuntimeError("Not all measured routes were exercised")
    emit(stage="summary",parity_shapes=count,selected_routes=selected,selected_wins_at_least_5pct=wins)
    print("ALL M2 MODEL DISPATCH PARITY CHECKS PASSED",flush=True)
if __name__=="__main__":main()
