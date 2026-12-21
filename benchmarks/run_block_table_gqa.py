"""Single-layer physical-block GQA ablation; device stream times, not serving.

Compare the existing bounded gather + PyTorch GQA implementation with a
direct block-table kernel. Random non-shared fragmented physical K/V and
ragged logical lengths, repeated graph replays for timing; no model quality
or serving qualification inferred from this microbenchmark.
"""
import argparse
import json
import math
import statistics
from pathlib import Path

from benchmarks.benchmark_cross_engine import save

CASES=((64,256),(128,256),(256,256),(128,512),(256,512))


def parse_cases(values):
    if values is None:
        return CASES
    parsed=tuple(tuple(map(int,v.split(":"))) for v in values)
    if not parsed or any(v not in CASES for v in parsed) or len(set(parsed))!=len(parsed):
        raise ValueError("Expected unique C64/128/256:256/512 cases from the supported matrix")
    return parsed


def reference(torch,q,k,v,table,lengths):
    from isocline_infer.models.paged_attention import vectorized_decode_attention
    b,nb=table.shape
    width=nb*16
    positions=torch.arange(width,device=q.device)
    valid=positions[None,:]<lengths[:,None]
    slots=table[:,positions//16]*16+positions[None,:]%16
    slots=torch.where(valid,slots,slots[:,:1])
    class Cache:
        def gather(self,layer_idx,indices):
            return tuple(x.view(-1,2,64).index_select(0,indices).transpose(0,1).unsqueeze(0)
                         for x in (k,v))
    cache=Cache()
    chunk=65536//width
    return torch.cat([vectorized_decode_attention(q[:,:,a:a+chunk,:],cache,0,
                     (slots[a:a+chunk].reshape(-1),valid[a:a+chunk]))
                     for a in range(0,b,chunk)],dim=2)


def metrics(torch,ref,out):
    if out.shape!=ref.shape or not bool(torch.isfinite(out).all()):
        return dict(passed=False,finite=False)
    a=ref.float();d=out.float()-a
    rms=float(d.square().mean().sqrt()/a.square().mean().sqrt().clamp_min(1e-8))
    max_abs=float(d.abs().max())
    return dict(passed=math.isfinite(rms) and rms<=.005 and max_abs<=.03,
                relative_rmse=rms,max_abs_error=max_abs,exact=bool(torch.equal(ref,out)),finite=True)


def time_graph(torch,fn,repeats):
    # Compile and warm up before capture, time steady replay only.
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out=fn()
    graph.replay()
    torch.cuda.synchronize()
    samples=[]
    for _ in range(repeats):
        a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(10):
            graph.replay()
        b.record();b.synchronize()
        samples.append(a.elapsed_time(b)/10)
    return dict(median_ms=statistics.median(samples),samples_ms=samples),out.clone()


def run_case(torch,b,w,repeats):
    from isocline_infer.kernels.block_table_gqa import block_table_gqa
    nb=w//16
    torch.manual_seed(1729+b+w)
    table=torch.randperm(b*nb,device="cuda",dtype=torch.long).view(b,nb)
    lengths=torch.randint(w-15,w+1,(b,),device="cuda",dtype=torch.long)
    lengths[0]=w
    k=torch.randn(b*nb,16,2,64,device="cuda",dtype=torch.float16)*.5
    v=torch.randn_like(k)*.5
    q=torch.randn(1,b,14,64,device="cuda",dtype=torch.float16).transpose(1,2)
    ref_fn=lambda:reference(torch,q,k,v,table,lengths)
    row=dict(batch=b,width=w,reference={},candidates={})
    row["reference"],ref=time_graph(torch,ref_fn,repeats)
    for warps in (4,8):
        fn=lambda:block_table_gqa(q,k,v,table,lengths,warps=warps)
        timing,out=time_graph(torch,fn,repeats)
        row["candidates"][str(warps)]=dict(timing=timing,parity=metrics(torch,ref,out),
                   speedup=row["reference"]["median_ms"]/timing["median_ms"])
    row["reference_after"],after=time_graph(torch,ref_fn,repeats)
    row["reference_exact"]=bool(torch.equal(ref,after))
    for v in row["candidates"].values():
        v["bracketed_speedup"]=min(row["reference"]["median_ms"],row["reference_after"]["median_ms"])/v["timing"]["median_ms"]
    return row


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--cases",nargs="+")
    p.add_argument("--repeats",type=int,default=5)
    a=p.parse_args()
    cases=parse_cases(a.cases)
    if a.output.exists() or not 2<=a.repeats<=10:
        p.error("Fresh output and repeats 2..10 required")
    import torch
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0)!=(8,6):
        raise RuntimeError("SM86 CUDA required")
    torch.backends.cuda.matmul.allow_tf32=False
    q=dict(scope=__doc__,complete=False,torch=str(torch.__version__),cuda=torch.version.cuda,cases=[])
    try:
        with torch.inference_mode():
            for b,w in cases:
                row=run_case(torch,b,w,a.repeats)
                q["cases"].append(row)
                print("BLOCK_GQA",json.dumps(row),flush=True)
                save(a.output,q)
        q["complete"]=True
    finally:
        save(a.output,q)


if __name__=="__main__":
    main()
