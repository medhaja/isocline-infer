"""SM86 FP16 projection roofline and synthetic GPU fusion preflight.

Not a serving benchmark; repeated synthetic weights may benefit from cache.
CUDA-event timings compare both eager launches and single-operation graphs.
"""
import argparse
import json
import math
import os
from pathlib import Path
import statistics
import subprocess


def geometry(config):
    d = int(config["hidden_size"])
    h = int(config["num_attention_heads"])
    if d <= 0 or h <= 0:
        raise ValueError("Positive hidden size and head count required")
    hd = int(config.get("head_dim", d // h))
    kv = int(config["num_key_value_heads"]) * hd
    i = int(config["intermediate_size"])
    l = int(config["num_hidden_layers"])
    v = int(config["vocab_size"])
    if min(d, h, hd, kv, i, l, v) <= 0 or h * hd != d or d % kv:
        raise ValueError("Unsupported projection geometry")
    return dict(hidden=d, kv=kv, intermediate=i, layers=l, vocab=v)


def cost(g, prompt=128, output=32):
    if min(prompt, output) <= 0:
        raise ValueError("Token budgets must be positive")
    d, k, i, l, v = (g[key] for key in
                     ("hidden", "kv", "intermediate", "layers", "vocab"))
    backbone = l * (2*d*d + 2*d*k + 3*d*i)
    head = d*v
    # Prefill produces the first output; each subsequent output needs
    # one more backbone position. Head assumed once per output.
    total_ops = 2*(backbone*(prompt+output-1) + head*output)
    return dict(backbone_macs_per_position=backbone,
                head_macs_per_output=head,
                projection_flops_per_output=total_ops/output,
                decode_projection_flops=2*(backbone+head),
                fp16_linear_weight_bytes=2*(backbone+head),
                head_decode_mac_fraction=head/(backbone+head))


def peak(sm_count, clock_mhz, fp16_fma_per_sm=512):
    if min(sm_count, clock_mhz, fp16_fma_per_sm) <= 0:
        raise ValueError("Positive hardware parameters required")
    return 2*sm_count*clock_mhz*1e6*fp16_fma_per_sm


def event_timings(torch, fn, repeats, samples=3, graph=False, label=""):
    captured = None
    if graph:
        # Warm and capture on the same non-default stream (cuBLAS handles
        # and allocator pools are initialized before graph capture).
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                fn()
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=stream):
            captured = fn()
        run = g.replay
    else:
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        run = fn
    values = []
    torch.cuda.nvtx.range_push(label)
    try:
        for _ in range(samples):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(repeats):
                run()
            end.record()
            end.synchronize()
            values.append(start.elapsed_time(end)/repeats)
    finally:
        torch.cuda.nvtx.range_pop()
    # Keep captured outputs alive until every graph replay finishes.
    del captured
    return dict(median_ms=statistics.median(values), samples_ms=values)


def gpu_snapshot():
    try:
        return subprocess.check_output(["nvidia-smi", "-i", "0",
            "--query-gpu=clocks.sm,clocks.mem,power.draw,power.limit,temperature.gpu,memory.used",
            "--format=csv,noheader,nounits"], text=True, timeout=5).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def bench(g, batches, repeats, modes):
    import torch
    import torch.nn.functional as F
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    p = torch.cuda.get_device_properties(0)
    if (p.major, p.minor) != (8, 6):
        raise RuntimeError("This benchmark's compute-rate assumptions target SM86")
    torch.manual_seed(321)
    d, k, i, v = (g[key] for key in ("hidden", "kv", "intermediate", "vocab"))
    result = dict(gpu=p.name, sm_count=p.multi_processor_count,
                  capability=[p.major, p.minor], torch=str(torch.__version__),
                  cuda=torch.version.cuda, rows=[], gpu_before=gpu_snapshot())
    with torch.inference_mode():
        # A 64 MiB source and destination are each larger than SM86's L2.
        # Count bytes read AND written; this is an effective copy bandwidth.
        a = torch.zeros(32*1024*1024, device="cuda", dtype=torch.float16)
        b = torch.empty_like(a)
        copy = event_timings(torch, lambda: b.copy_(a), repeats,
                             graph=True, label="large_device_copy")
        copy["effective_GBps"] = 2*a.numel()*a.element_size() / (copy["median_ms"]*1e6)
        result["device_copy"] = copy
        del a, b
        for name, width, splits, bias in (
                ("qkv",d,(d,k,k),True), ("gate_up",d,(i,i),False),
                ("o_proj",d,(d,),False), ("down_proj",i,(d,),False),
                ("lm_head",d,(v,),False)):
            w = torch.randn((sum(splits),width),device="cuda",dtype=torch.float16)*0.02
            z = torch.randn(sum(splits),device="cuda",dtype=torch.float16)*0.01 if bias else None
            weights = w.split(splits,dim=0)
            biases = z.split(splits) if z is not None else (None,)*len(splits)
            for m in batches:
                # Serving projects only selected output positions to vocabulary.
                if name == "lm_head" and m > 32:
                    continue
                x = torch.randn((m,width),device="cuda",dtype=torch.float16)
                def split():
                    return tuple(F.linear(x, wi, bi) for wi,bi in zip(weights,biases))
                def packed():
                    return F.linear(x,w,z).split(splits,dim=-1)
                pair = len(splits)>1
                approaches = {"split":split,"packed":packed} if pair else {"linear":lambda:F.linear(x,w,z)}
                row = dict(group=name, M=m, K=width, N=sum(splits),
                           flops=2*m*width*sum(splits), timings={})
                if pair:
                    ref = torch.cat(split(),dim=-1).float()
                    candidate = torch.cat(packed(),dim=-1).float()
                    diff = candidate-ref
                    rmse = (diff.square().mean()/ref.square().mean().clamp_min(1e-30)).sqrt().item()
                    row["numeric"] = dict(relative_rmse=rmse,max_abs=diff.abs().max().item(),
                                          finite=bool(torch.isfinite(candidate).all().item()),
                                          exact=bool(torch.equal(ref,candidate)))
                    del ref,candidate,diff
                for mode in modes:
                    row["timings"][mode]={}
                    # Alternate order by batch parity to limit ordering bias.
                    items=list(approaches.items())
                    if batches.index(m)%2: items.reverse()
                    for label,fn in items:
                        t=event_timings(torch,fn,repeats,graph=mode=="graph",
                                        label=f"{name}_M{m}_{label}_{mode}")
                        t["effective_TFLOPS"]=row["flops"]/(t["median_ms"]*1e9)
                        row["timings"][mode][label]=t
                    if pair:
                        t=row["timings"][mode]
                        row["timings"][mode]["packed_speedup"]=t["split"]["median_ms"]/t["packed"]["median_ms"]
                result["rows"].append(row)
                print(json.dumps(row),flush=True)
                del x
            del weights,biases,w,z
        torch.cuda.synchronize()
    result["gpu_after"]=gpu_snapshot()
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-path",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--prompt",type=int,default=128)
    p.add_argument("--generation",type=int,default=32)
    p.add_argument("--clock-mhz",type=float,default=1703)
    p.add_argument("--sm-count",type=int,default=30)
    p.add_argument("--batches",nargs="+",type=int,default=[1,8,32,128,512,1024,4096])
    p.add_argument("--repeats",type=int,default=20)
    p.add_argument("--modes",nargs="+",choices=("eager","graph"),default=["eager","graph"])
    p.add_argument("--math-only",action="store_true")
    a=p.parse_args()
    if a.output.exists() or min(a.prompt,a.generation,a.clock_mhz,a.sm_count,a.repeats,*a.batches)<=0:
        p.error("Use fresh output and positive arguments")
    if len(set(a.batches))!=len(a.batches) or max(a.batches)>4096 or len(set(a.modes))!=len(a.modes):
        p.error("Unique batches in 1..4096 and unique modes required")
    if not math.isfinite(a.clock_mhz):
        p.error("Clock must be finite")
    os.environ["MKL_THREADING_LAYER"]="GNU"
    os.environ.pop("MKL_SERVICE_FORCE_INTEL",None)
    config=json.loads((a.model_path/"config.json").read_text())
    g=geometry(config)
    c=cost(g,a.prompt,a.generation)
    pmax=peak(a.sm_count,a.clock_mhz)
    report=dict(schema=1,scope="synthetic projection preflight, not serving throughput",
                model_path=str(a.model_path.resolve()),geometry=g,cost=c,
                assumed_sm_count=a.sm_count,assumed_sm_clock_mhz=a.clock_mhz,
                assumed_dense_fp16_peak_TFLOPS=pmax/1e12,
                arithmetic_only_output_tps=pmax/c["projection_flops_per_output"],
                arithmetic_only_decode_tps=pmax/c["decode_projection_flops"],
                prompt=a.prompt,generation=a.generation,complete=False)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    # Retain hardware/math evidence even if the GPU preflight fails.
    def save():
        a.output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    save()
    try:
        if not a.math_only:
            report["gpu"]=bench(g,a.batches,a.repeats,a.modes)
            if report["gpu"]["sm_count"]!=a.sm_count:
                raise ValueError("Actual SM count differs from ceiling assumption")
        report["complete"]=True
    finally:
        save()
    print(json.dumps({key:value for key,value in report.items() if key!="gpu"},indent=2))


if __name__=="__main__":
    main()
