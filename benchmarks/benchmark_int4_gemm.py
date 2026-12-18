"""CUDA Graph event timing: original FP16 vs cached dequantized FP16 vs W4A16."""
import argparse
import json
import torch
import torch.nn.functional as F
from benchmarks.benchmark_int8_gemv import measure
from isocline_infer.kernels.int4_gemv import forward as gemv, load_extension as load_gemv
from isocline_infer.kernels.int4_gemm import forward as gemm, load_extension as load_gemm
from isocline_infer.models.int4_quantization import Int4Linear, quantize_groupwise_int4


@torch.no_grad()
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--group-size",type=int,choices=[32,64,128],default=64)
    p.add_argument("--rows",type=int,nargs="+",default=[1,2,4,8,16,32,64])
    p.add_argument("--ops",type=int,default=8)
    p.add_argument("--replays",type=int,default=100)
    p.add_argument("--repeats",type=int,default=5)
    a=p.parse_args()
    if min(a.rows+[a.ops,a.replays,a.repeats]) <= 0:
        p.error("positive values required")
    load_gemv(); load_gemm()
    torch.manual_seed(123)
    g=a.group_size
    print(json.dumps({"gpu":torch.cuda.get_device_name(),"torch":torch.__version__,
                      "group_size":g,"ops":a.ops,"replays":a.replays,"repeats":a.repeats}),flush=True)
    print("K,N,M,fp16_us,cached_dequant_fp16_us,int4_reference_us,int4_gemv_us,int4_gemm_us,gemv_over_gemm,fp16_over_gemm,reference_over_gemm,relative_rmse,max_abs_error",flush=True)
    for k,n,has_bias in [(896,896,True),(896,128,True),(896,4864,False),(4864,896,False)]:
        w=(torch.randn(n,k,device="cuda")/k**.5).half()
        p4,s=quantize_groupwise_int4(w,g)
        b=(torch.randn(n,device="cuda")*.1).half() if has_bias else None
        ref=Int4Linear(p4,s,k,g,b)
        cached=ref.dequantize()
        for m in a.rows:
            x=torch.randn(m,k,device="cuda",dtype=torch.float16)
            funcs=[lambda:F.linear(x,w,b),lambda:F.linear(x,cached,b),
                   lambda:ref(x),lambda:gemv(x,p4,s,g,b),lambda:gemm(x,p4,s,g,b)]
            y,r=funcs[4]().float(),funcs[2]().float()
            torch.testing.assert_close(funcs[3]().float(),r,atol=.006,rtol=.005)
            torch.testing.assert_close(y,r,atol=.006,rtol=.005)
            err=y-r
            rel=(err.square().mean().sqrt()/r.square().mean().sqrt().clamp_min(1e-12)).item()
            maximum=err.abs().max().item()
            times=[0.]*5
            for i in range(5):
                j=(i+m+k+n)%5
                times[j]=measure(funcs[j],a.ops,a.replays,a.repeats)
            f,c,reference,v1,v2=times
            print(f"{k},{n},{m},{f:.3f},{c:.3f},{reference:.3f},{v1:.3f},{v2:.3f},{v1/v2:.3f},{f/v2:.3f},{reference/v2:.3f},{rel:.6f},{maximum:.6f}",flush=True)
    print("ALL NATIVE INT4 GEMM BENCHMARK PARITY CHECKS PASSED",flush=True)


if __name__=="__main__":
    main()
