"""Standalone CUDA Graph microbenchmark of INT4 tile/fragment candidates."""
import argparse
import json
import math

import torch
import torch.nn.functional as F

from benchmarks.benchmark_int4_gemm_splitk import measure
from isocline_infer.kernels import int4_gemv,int4_gemm,int4_gemm_splitk,int4_tensor_tiled
from isocline_infer.kernels.int4_dispatch_profile import SHAPES
from isocline_infer.models.int4_native_model import prepare_int4_backend
from isocline_infer.models.int4_quantization import Int4Linear,quantize_groupwise_int4


def emit(**record):
    print(json.dumps(record,allow_nan=False),flush=True)


@torch.no_grad()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profile",default="int4_dispatch_sm86_g64.json")
    p.add_argument("--rows",type=int,nargs="+",default=[1,4,8,16,32,64,128,256])
    p.add_argument("--ops",type=int,default=8)
    p.add_argument("--replays",type=int,default=60)
    p.add_argument("--repeats",type=int,default=5)
    a=p.parse_args()
    if min(a.rows+[a.ops,a.replays,a.repeats])<=0 or len(set(a.rows))!=len(a.rows):
        p.error("Positive, unique row counts and positive timing args required")
    if not torch.cuda.is_available():raise RuntimeError("CUDA required")
    int4_gemv.load_extension();int4_gemm.load_extension()
    int4_gemm_splitk.load_extension();int4_tensor_tiled.load_extension()
    g=64
    adaptive=prepare_int4_backend("cuda",torch.float16,g,backend="adaptive",profile_path=a.profile)
    properties=torch.cuda.get_device_properties(torch.cuda.current_device())
    torch.manual_seed(812)
    emit(stage="settings",gpu=properties.name,torch=str(torch.__version__),
         capability=list(torch.cuda.get_device_capability()),sm_count=properties.multi_processor_count,
         group_size=g,tiles=list(int4_tensor_tiled.TILES),rows=a.rows,
         ops=a.ops,replays=a.replays,repeats=a.repeats,profile=a.profile)
    new_names=tuple("tiled_"+t for t in int4_tensor_tiled.TILES)
    count=wins=0
    for (k,n),has_bias in SHAPES.items():
        w=(torch.randn(n,k,device="cuda")/k**.5).half()
        packed,scales=quantize_groupwise_int4(w,g)
        b=(torch.randn(n,device="cuda")*.1).half() if has_bias else None
        ref=Int4Linear(packed,scales,k,g,b)
        for m in a.rows:
            x=torch.randn(m,k,device="cuda",dtype=torch.float16)
            funcs={"fp16":lambda:F.linear(x,w,b),
                   "int4_reference":lambda:ref(x),
                   "gemv":lambda:int4_gemv.forward(x,packed,scales,g,b),
                   "gemm":lambda:int4_gemm.forward(x,packed,scales,g,b),
                   "splitk_auto":lambda:int4_gemm_splitk.forward(x,packed,scales,g,b),
                   "adaptive":lambda:adaptive(x,packed,scales,g,b)}
            # GEMV is a small-batch kernel. Avoid timing its very
            # expensive O(M) repeated weight loads at prefill sizes.
            if m>64:
                del funcs["gemv"]
            old_names=tuple(n for n in ("gemv","gemm","splitk_auto","adaptive") if n in funcs)
            funcs.update({"tiled_"+tile:(lambda tile=tile:
                int4_tensor_tiled.forward(x,packed,scales,g,b,tile=tile))
                for tile in int4_tensor_tiled.TILES})
            expected=ref(x).float()
            errors={}
            for name in old_names+new_names:
                actual=funcs[name]().float()
                try:
                    torch.testing.assert_close(actual,expected,atol=.006,rtol=.005)
                except AssertionError as exc:
                    raise AssertionError(f"{name}: parity failed for K={k}, N={n}, M={m}") from exc
                err=actual-expected
                errors[name]={"max_abs":err.abs().max().item(),
                    "relative_rmse":(err.square().mean().sqrt()/
                    expected.square().mean().sqrt().clamp_min(1e-12)).item()}
            order=list(funcs);shift=(m+k+n)%len(order)
            order=order[shift:]+order[:shift]
            timings={name:measure(funcs[name],a.ops,a.replays,a.repeats) for name in order}
            if not all(math.isfinite(t) and t>0 for t in timings.values()):
                raise RuntimeError("Invalid CUDA event timing")
            old=min(old_names,key=timings.__getitem__)
            new=min(new_names,key=timings.__getitem__)
            ratio=timings[old]/timings[new]
            significant=ratio>=1.05
            count+=1;wins+=int(significant)
            emit(stage="shape",k=k,n=n,m=m,bias=has_bias,
                 adaptive_backend=adaptive.backend(x,packed,g,b),
                 timings_us=timings,best_previous=old,best_tiled=new,
                 speedup_vs_best_previous=ratio,
                 speedup_vs_adaptive=timings["adaptive"]/timings[new],
                 significant_win=significant,errors=errors)
    emit(stage="summary",parity_shapes=count,tiled_wins_at_least_5pct=wins,
         notes="Standalone graph-event kernel timing only; no model or HTTP acceleration claim.")
    print("ALL INT4 TENSOR TILED BENCHMARK PARITY CHECKS PASSED",flush=True)


if __name__=="__main__":
    main()
