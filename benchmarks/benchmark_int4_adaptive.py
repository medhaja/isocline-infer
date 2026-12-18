"""Benchmark profile-selected dispatch versus direct selected kernel and FP16."""
import argparse
import torch
import torch.nn.functional as F
from benchmarks.benchmark_int4_gemm_splitk import measure
from isocline_infer.kernels import int4_gemv, int4_gemm, int4_gemm_splitk
from isocline_infer.kernels.int4_adaptive import Int4Adaptive
from isocline_infer.kernels.int4_dispatch_profile import DispatchProfile, SHAPES, ROWS
from isocline_infer.models.int4_quantization import Int4Linear, quantize_groupwise_int4

@torch.no_grad()
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--profile",required=True)
    parser.add_argument("--ops",type=int,default=8)
    parser.add_argument("--replays",type=int,default=100)
    parser.add_argument("--repeats",type=int,default=5)
    a=parser.parse_args()
    if min(a.ops,a.replays,a.repeats)<1: parser.error("positive timing arguments required")
    p=DispatchProfile.load(a.profile)
    adaptive=Int4Adaptive(p,"cuda")
    group=p.group_size
    torch.manual_seed(312)
    print("K,N,M,backend,fp16_us,direct_us,adaptive_us,fp16_over_adaptive,direct_over_adaptive",flush=True)
    for (k,n),bias in SHAPES.items():
        w=(torch.randn(n,k,device="cuda")/k**.5).half()
        q,s=quantize_groupwise_int4(w,group)
        b=(torch.randn(n,device="cuda")*.1).half() if bias else None
        ref=Int4Linear(q,s,k,group,b)
        for m in ROWS:
            x=torch.randn(m,k,device="cuda",dtype=torch.float16)
            choice=adaptive.backend(x,q,group,b)
            if choice=="v1":
                direct=lambda:int4_gemv.forward(x,q,s,group,b)
            elif choice=="v2":
                direct=lambda:int4_gemm.forward(x,q,s,group,b)
            else:
                direct=lambda:int4_gemm_splitk.forward(x,q,s,group,b,split_k=int(choice[4:]))
            run=lambda:adaptive(x,q,s,group,b)
            torch.testing.assert_close(run(),ref(x),atol=.006,rtol=.005)
            torch.testing.assert_close(run(),direct(),atol=0,rtol=0)
            funcs=(lambda:F.linear(x,w,b),direct,run)
            times=[0.]*3
            for j in ((m+i)%3 for i in range(3)):
                times[j]=measure(funcs[j],a.ops,a.replays,a.repeats)
            fp,d,ad=times
            print(f"{k},{n},{m},{choice},{fp:.3f},{d:.3f},{ad:.3f},{fp/ad:.3f},{d/ad:.3f}",flush=True)
    print("ALL NATIVE INT4 ADAPTIVE BENCHMARK PARITY CHECKS PASSED",flush=True)

if __name__=="__main__":
    main()
