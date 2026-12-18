"""Compare FP16, INT4 reference, V1, V2 and V3 on identical inputs.
CUDA Graph event timing; excludes startup and quantization. No HTTP claims.
"""
import argparse
import json
import statistics
import torch
import torch.nn.functional as F
from isocline_infer.kernels.int4_gemv import forward as v1, load_extension as load_v1
from isocline_infer.kernels.int4_gemm import forward as v2, load_extension as load_v2
from isocline_infer.kernels.int4_gemm_splitk import forward as v3, load_extension as load_v3
from isocline_infer.models.int4_quantization import Int4Linear, quantize_groupwise_int4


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
    p.add_argument('--group-size',type=int,choices=[32,64,128],default=64)
    p.add_argument('--rows',type=int,nargs='+',default=[1,2,4,8,16,32,64])
    p.add_argument('--splits',type=int,nargs='+',default=[1,2,4,8,16,32],
                   help='Explicit requested Split-K counts; auto is always measured.')
    p.add_argument('--ops',type=int,default=8)
    p.add_argument('--replays',type=int,default=100)
    p.add_argument('--repeats',type=int,default=5)
    a=p.parse_args()
    if min(a.rows+[a.ops,a.replays,a.repeats]) <= 0: p.error('positive values required')
    if any(not 1 <= s <= 32 for s in a.splits): p.error('splits must be in [1,32]')
    requested=list(dict.fromkeys(a.splits))
    group=a.group_size
    load_v1(); load_v2(); load_v3(); torch.manual_seed(123)
    props=torch.cuda.get_device_properties(torch.cuda.current_device())
    names=['fp16','int4_reference','v1','v2','v3_auto']
    names += ['v3_s'+str(s) for s in requested]
    print(json.dumps({'gpu':torch.cuda.get_device_name(), 'torch':torch.__version__,
                      'sm_count':props.multi_processor_count,'group_size':group,
                      'ops':a.ops,'replays':a.replays,'repeats':a.repeats,
                      'requested_splits':requested}),flush=True)
    header=['K','N','M']+[name+'_us' for name in names]
    header += ['v3_best','v3_best_us','fp16_over_v3_best','v2_over_v3_best',
               'v3_auto_relative_rmse','v3_auto_max_abs_error','fastest_int4']
    print(','.join(header),flush=True)
    for k,n,has_bias in [(896,896,True),(896,128,True),(896,4864,False),(4864,896,False)]:
        w=(torch.randn(n,k,device='cuda')/k**0.5).half()
        q,s=quantize_groupwise_int4(w,group)
        b=(torch.randn(n,device='cuda')*.1).half() if has_bias else None
        ref=Int4Linear(q,s,k,group,b)
        for m in a.rows:
            x=torch.randn(m,k,device='cuda',dtype=torch.float16)
            funcs=[lambda:F.linear(x,w,b),lambda:ref(x),
                   lambda:v1(x,q,s,group,b),lambda:v2(x,q,s,group,b),lambda:v3(x,q,s,group,b)]
            funcs += [lambda split=split: v3(x,q,s,group,b,split_k=split) for split in requested]
            r=funcs[1]().float()
            for name,fn in zip(names[2:],funcs[2:]):
                try:
                    torch.testing.assert_close(fn().float(),r,atol=.006,rtol=.005)
                except AssertionError as exc:
                    raise AssertionError(f'{name}: parity failed for K={k},N={n},M={m}') from exc
            err=funcs[4]().float()-r
            rel=(err.square().mean().sqrt()/r.square().mean().sqrt().clamp_min(1e-12)).item()
            maximum=err.abs().max().item()
            times=[0.]*len(funcs)
            shift=(m+k+n)%len(funcs)
            for j in [(shift+i)%len(funcs) for i in range(len(funcs))]:
                times[j]=measure(funcs[j],a.ops,a.replays,a.repeats)
            best=min(range(4,len(times)),key=times.__getitem__)
            best_int4=min(range(1,len(times)),key=times.__getitem__)
            row=[str(k),str(n),str(m)]+[f'{t:.3f}' for t in times]
            row += [names[best],f'{times[best]:.3f}',f'{times[0]/times[best]:.3f}',
                    f'{times[3]/times[best]:.3f}',f'{rel:.6f}',f'{maximum:.6f}',names[best_int4]]
            print(','.join(row),flush=True)
    print('ALL NATIVE INT4 SPLIT-K BENCHMARK PARITY CHECKS PASSED',flush=True)


if __name__=='__main__': main()
