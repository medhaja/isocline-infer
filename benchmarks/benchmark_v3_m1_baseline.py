"""V3-M1: fixed-workload eager/graph baseline and independent eager traces.

No HTTP, scheduler, tokenizer, or model-quality benchmark claims. The normal
timing runs never enter a profiler context.
"""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

from benchmarks.v3_m1_metrics import (
    compare_modes, kernel_summary, parse_case, summarize, validate_case,
)
from run_isocline_infer_v2 import PROFILES, clean_environment, plan


def write(path, result):
    path.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")


def commit_id():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, timeout=5,
            stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def prompt_ids(batch, length, vocab, seed):
    rng = random.Random(seed)
    return [[rng.randrange(vocab) for _ in range(length)] for _ in range(batch)]


def digest(tokens):
    return hashlib.sha256(json.dumps(tokens, separators=(",", ":")).encode()).hexdigest()


def graph_counts(executor):
    g = executor.decode_graphs
    return (g.captures, g.replays, g.greedy_replays) if g is not None else (0, 0, 0)


def graph_delta(before, after):
    return dict(zip(("captures", "replays", "greedy_replays"),
                    (b-a for a, b in zip(before, after))))


def measured(torch, fn):
    """Wall and CUDA event span; the latter includes host-induced stream gaps."""
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    stop = torch.cuda.Event(enable_timing=True)
    t0 = time.perf_counter()
    start.record()
    result = fn()
    stop.record()
    stop.synchronize()
    return result, (time.perf_counter()-t0)*1000, start.elapsed_time(stop)


def prefill(executor, states, prompts, ranges):
    from isocline_infer.engine.batch import BatchItem
    output = None
    for lo, hi in ranges:
        output = executor.execute_batch(
            [BatchItem(state, ids[lo:hi]) for state, ids in zip(states, prompts)],
            greedy=True)
    return [int(x) for x in output.tolist()]


def decode(executor, states, first, steps):
    from isocline_infer.engine.batch import BatchItem
    next_ids = first
    generated = [[x] for x in first]
    for _ in range(steps):
        output = executor.execute_batch(
            [BatchItem(state, [token]) for state, token in zip(states, next_ids)],
            greedy=True)
        next_ids = [int(x) for x in output.tolist()]
        for row, token in zip(generated, next_ids):
            row.append(token)
    return generated


def release(executor, states):
    for state in states:
        if not state.closed:
            executor.release_request(state)
    executor.clear_prefix_cache()
    executor.cache.allocator.check_invariants()
    if executor.cache.allocator.num_free != executor.cache.num_blocks:
        raise RuntimeError("KV allocator did not return to idle")


def run_trial(torch, executor, prompts, ranges, steps):
    states = []
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    try:
        for i in range(len(prompts)):
            states.append(executor.create_request(f"m1-{i}"))
        before = torch.cuda.memory_allocated()
        first, prefill_wall, prefill_span = measured(
            torch, lambda: prefill(executor, states, prompts, ranges))
        g0 = graph_counts(executor)
        tokens, decode_wall, decode_span = measured(
            torch, lambda: decode(executor, states, first, steps))
        g1 = graph_counts(executor)
        if any(state.length != len(prompt)+steps for state, prompt in zip(states, prompts)):
            raise RuntimeError("Unexpected KV sequence length")
        if any(len(row) != steps+1 or any(not 0 <= t < executor.model.config.vocab_size for t in row)
               for row in tokens):
            raise RuntimeError("Unexpected generated token IDs")
        return dict(prefill_wall_ms=prefill_wall, prefill_cuda_span_ms=prefill_span,
                    decode_wall_ms=decode_wall, decode_cuda_span_ms=decode_span,
                    allocated_before_mib=before/2**20,
                    peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                    peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
                    graph=graph_delta(g0, g1), token_digest=digest(tokens))
    finally:
        if not executor.failed:
            release(executor, states)


def summarize_trials(samples, batch, prompt, steps, mode):
    fields = ("prefill_wall_ms", "prefill_cuda_span_ms", "decode_wall_ms",
              "decode_cuda_span_ms", "allocated_before_mib", "peak_allocated_mib",
              "peak_reserved_mib")
    row = {key:summarize([x[key] for x in samples]) for key in fields}
    parity = len({x["token_digest"] for x in samples}) == 1
    expected = steps if mode == "graph" else 0
    graph_valid = all(x["graph"] == dict(captures=0, replays=expected, greedy_replays=expected)
                      for x in samples)
    row.update(mode=mode, batch=batch, prompt_tokens=prompt, decode_steps=steps,
               repeat_token_parity=parity, graph_valid=graph_valid,
               valid=parity and graph_valid,
               token_digest=samples[0]["token_digest"], samples=samples,
               prefill_input_tps=batch*prompt*1000/row["prefill_wall_ms"]["median"],
               decode_tokens_per_s=batch*steps*1000/row["decode_wall_ms"]["median"])
    return row


def capture_trace(torch, executor, prompts, ranges, steps, directory, activity):
    """Separate eager-only traces for prefill and decode. No timing claims."""
    from torch.profiler import profile, ProfilerActivity, record_function
    activities = [ProfilerActivity.CPU]
    if activity == "cuda":
        if ProfilerActivity.CUDA not in torch.profiler.supported_activities():
            raise RuntimeError("PyTorch reports CUDA profiler activity unavailable")
        activities.append(ProfilerActivity.CUDA)
    states=[]
    results=[]
    try:
        for i in range(len(prompts)):
            states.append(executor.create_request(f"trace-{i}"))
        for phase in ("prefill", "decode"):
            torch.cuda.synchronize()
            with profile(activities=activities) as prof:
                with record_function("isocline_v3_m1_" + phase):
                    if phase == "prefill":
                        first=prefill(executor, states, prompts, ranges)
                    else:
                        decode(executor, states, first, steps)
                    torch.cuda.synchronize()
            path=directory/(phase+"_trace.json")
            prof.export_chrome_trace(str(path))
            metrics=kernel_summary(json.loads(path.read_text(encoding="utf-8")))
            results.append(dict(phase=phase, trace=path.name, requested_activity=activity,
                                kernel_activity_observed=metrics["kernel_count"]>0,
                                **metrics))
        return results
    finally:
        if not executor.failed:
            release(executor, states)


def run(args):
    p=plan(args.profile)
    config=p["config"]
    graph_limit=int(p["environment"]["ISOCLINE_INFER_GRAPH_MAX_CONTEXT"])
    case_list=[parse_case(x) for x in args.cases]
    if len(set(case_list))!=len(case_list):
        raise ValueError("Duplicate benchmark cases")
    ranges={case:validate_case(*case, args.decode_steps, config, graph_limit) for case in case_list}
    env=clean_environment(os.environ,p["environment"])
    os.environ.clear()
    os.environ.update(env)
    import torch
    from isocline_infer.models.weight_loader import load_model
    from isocline_infer.kernels.preload import preload_cuda_extensions
    from isocline_infer.engine.batch_executor import BatchedModelExecutor

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")
    if torch.cuda.get_device_name(0)!="NVIDIA GeForce RTX 3060 Laptop GPU" or torch.cuda.get_device_capability(0)!=(8,6):
        raise RuntimeError("V3-M1 baseline targets the validated RTX 3060 Laptop GPU")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.manual_seed(args.seed)
    output=Path(args.output_dir).resolve()
    output.mkdir(parents=True,exist_ok=False)
    props=torch.cuda.get_device_properties(0)
    report=dict(schema=1,commit=commit_id(),profile=args.profile,config=config,profile_environment=p["environment"],
                python=sys.version,platform=sys.platform,torch=str(torch.__version__),
                cuda=torch.version.cuda,gpu=props.name,sm_count=props.multi_processor_count,
                total_vram_mib=props.total_memory/2**20,seed=args.seed,warmup=args.warmup,
                repeats=args.repeats,decode_steps=args.decode_steps,scope="direct_paged_executor",
                cases=[],trace=[],errors=[],complete=False)
    write(output/"summary.json",report)
    try:
        model=load_model(config["model_path"]).eval()
        preload_cuda_extensions()
        torch.cuda.synchronize()
        for batch,prompt in case_list:
            prompts=prompt_ids(batch,prompt,model.config.vocab_size,args.seed)
            result=dict(batch=batch,prompt_tokens=prompt,prefill_chunks=ranges[(batch,prompt)],modes={})
            report["cases"].append(result)
            for mode in ("eager","graph"):
                os.environ["ISOCLINE_INFER_BATCHED_GRAPH"]="1" if mode=="graph" else "0"
                executor=BatchedModelExecutor(model,num_blocks=config["num_blocks"],block_size=config["block_size"])
                try:
                    if (executor.decode_graphs is not None)!=(mode=="graph"):
                        raise RuntimeError("Requested graph mode did not activate")
                    warm=[run_trial(torch,executor,prompts,ranges[(batch,prompt)],args.decode_steps)
                          for _ in range(args.warmup)]
                    samples=[run_trial(torch,executor,prompts,ranges[(batch,prompt)],args.decode_steps)
                             for _ in range(args.repeats)]
                    row=summarize_trials(samples,batch,prompt,args.decode_steps,mode)
                    row["warmup_graphs"]=[x["graph"] for x in warm]
                    result["modes"][mode]=row
                    print(json.dumps(dict(case=f"{batch}x{prompt}",mode=mode,
                        decode_tokens_per_s=row["decode_tokens_per_s"],valid=row["valid"],
                        prefill_wall_ms=row["prefill_wall_ms"]["median"],
                        decode_wall_ms=row["decode_wall_ms"]["median"]),allow_nan=False),flush=True)
                    write(output/"summary.json",report)
                finally:
                    del executor
                    gc.collect()
                    torch.cuda.empty_cache()
            result["comparison"]=compare_modes(result["modes"]["eager"],result["modes"]["graph"])
            write(output/"summary.json",report)
        # Leave all normal timings complete before starting any profiler activity.
        if args.trace!="none":
            batch,prompt=case_list[0]
            prompts=prompt_ids(batch,prompt,model.config.vocab_size,args.seed)
            os.environ["ISOCLINE_INFER_BATCHED_GRAPH"]="0"
            executor=BatchedModelExecutor(model,num_blocks=config["num_blocks"],block_size=config["block_size"])
            try:
                run_trial(torch,executor,prompts,ranges[(batch,prompt)],args.decode_steps)
                report["trace"]=capture_trace(torch,executor,prompts,ranges[(batch,prompt)],
                                             args.decode_steps,output,args.trace)
                report["trace_case"]=f"{batch}x{prompt}"
                if args.trace=="cuda" and not all(r["kernel_activity_observed"] for r in report["trace"]):
                    report["trace_error"]="CUDA kernel events absent from at least one trace"
            except Exception as exc:
                report["trace_error"]=f"{type(exc).__name__}: {exc}"
                print("TRACE FAILED:",report["trace_error"],flush=True)
            finally:
                del executor
                gc.collect()
                torch.cuda.empty_cache()
        report["complete"]=True
        report["qualified"]=all(c["comparison"]["qualified"] for c in report["cases"])
    except Exception as exc:
        report["errors"].append(f"{type(exc).__name__}: {exc}")
        raise
    finally:
        write(output/"summary.json",report)
    print(json.dumps(dict(complete=report["complete"],qualified=report["qualified"],
                         trace_error=report.get("trace_error"),summary=str(output/"summary.json"))),flush=True)
    return 0 if report["qualified"] and not report.get("trace_error") else 1


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile",choices=PROFILES,default="small-fp16")
    parser.add_argument("--cases",nargs="+",default=["1x128","4x384"])
    parser.add_argument("--decode-steps",type=int,default=16)
    parser.add_argument("--warmup",type=int,default=2)
    parser.add_argument("--repeats",type=int,default=3)
    parser.add_argument("--seed",type=int,default=20261219)
    parser.add_argument("--trace",choices=["none","cuda","cpu"],default="none")
    parser.add_argument("--output-dir",required=True)
    args=parser.parse_args()
    if args.warmup<1 or args.repeats<2:
        parser.error("At least one warmup and two measured repeats required")
    raise SystemExit(run(args))


if __name__=="__main__":
    main()
