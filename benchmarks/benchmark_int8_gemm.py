"""Compare original FP16, INT8 reference, native INT8 V1, and V2 on identical inputs.
CUDA Graph event timing; excludes startup and quantization. No HTTP claims.
"""
import argparse
import json
import statistics
import torch
import torch.nn.functional as F
from isocline_infer.kernels.int8_gemv import forward as v1, load_extension as load_v1
from isocline_infer.kernels.int8_gemm import forward as v2, load_extension as load_v2
from isocline_infer.models.quantization import quantize_per_channel_int8


def measure(fn, ops, replays, repeats):
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(5): fn()
    torch.cuda.current_stream().wait_stream(side)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(ops):
            out = fn()
    for _ in range(5): g.replay()
    torch.cuda.synchronize()
    times=[]
    for _ in range(repeats):
        a,b = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(replays): g.replay()
        b.record(); b.synchronize()
        times.append(a.elapsed_time(b)*1000/(ops*replays))
    return statistics.median(times)


@torch.no_grad()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--rows',type=int,nargs='+',default=[1,2,4,8,16,32,64])
    p.add_argument('--ops',type=int,default=8)
    p.add_argument('--replays',type=int,default=100)
    p.add_argument('--repeats',type=int,default=5)
    a=p.parse_args()
    if min(a.rows+[a.ops,a.replays,a.repeats]) <= 0: p.error('positive values required')
    load_v1(); load_v2(); torch.manual_seed(123)
    print(json.dumps({'gpu':torch.cuda.get_device_name(), 'torch':torch.__version__, 'ops':a.ops,'replays':a.replays,'repeats':a.repeats}),flush=True)
    print('K,N,M,fp16_us,int8_reference_us,v1_us,v2_us,fp16_over_v2,reference_over_v2,v1_over_v2,v2_relative_rmse,v2_max_abs_error',flush=True)
    for k,n,has_bias in [(896,896,True),(896,128,True),(896,4864,False),(4864,896,False)]:
        w=(torch.randn(n,k,device='cuda')/k**0.5).half()
        q,s=quantize_per_channel_int8(w)
        b=(torch.randn(n,device='cuda')*.1).half() if has_bias else None
        for m in a.rows:
            x=torch.randn(m,k,device='cuda',dtype=torch.float16)
            funcs=[lambda:F.linear(x,w,b),lambda:F.linear(x,(q*s[:,None]).half(),b),lambda:v1(x,q,s,b),lambda:v2(x,q,s,b)]
            y,r=funcs[3]().float(),funcs[1]().float()
            torch.testing.assert_close(funcs[2]().float(),r,atol=.006,rtol=.005)
            torch.testing.assert_close(y,r,atol=.006,rtol=.005)
            err=y-r
            rel=(err.square().mean().sqrt()/r.square().mean().sqrt().clamp_min(1e-12)).item()
            maximum=err.abs().max().item()
            # Rotate order across shapes to reduce fixed ordering bias.
            times=[0.,0.,0.,0.]; shift=(m+k+n)%4
            for j in [(shift+i)%4 for i in range(4)]:
                times[j]=measure(funcs[j],a.ops,a.replays,a.repeats)
            f,ref,t1,t2=times
            print(f'{k},{n},{m},{f:.3f},{ref:.3f},{t1:.3f},{t2:.3f},{f/t2:.3f},{ref/t2:.3f},{t1/t2:.3f},{rel:.6f},{maximum:.6f}',flush=True)
    print('ALL NATIVE INT8 BENCHMARK PARITY CHECKS PASSED',flush=True)


if __name__=='__main__': main()
