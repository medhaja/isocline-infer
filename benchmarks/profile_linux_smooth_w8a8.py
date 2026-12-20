"""Warm executor profiling with identical C32 teacher-forced histories.

This is not HTTP throughput. Nsight node tracing changes performance; use
untraced timings separately. No model or serving dispatch changes.
"""
import argparse
from contextlib import contextmanager
from importlib.metadata import version
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

from benchmarks.benchmark_cross_engine import digest, save
from benchmarks.run_linux_batch_numerics import select_trial
from benchmarks.run_linux_fp16_comparison import ROOT, configure_linux_threading
from benchmarks.run_linux_w8a8_ablation import overrides
from benchmarks.run_sglang_comparison import baseline, load
from benchmarks.run_gpu_roofline import gpu_snapshot


def teacher_inputs(meta, manifest, trial, prompts, teacher, model, vocab):
    if (not meta.get("complete") or not meta.get("smooth")
            or meta["workload_sha256"] != digest(manifest)
            or meta["case"] != trial["id"]
            or meta["prompt_ids_sha256"] != digest(prompts)
            or Path(meta["model"]).resolve() != model
            or not meta["results"]["smooth_combined"]["numerical_gate"]):
        raise ValueError("Use the original complete smooth W8A8 numerics run")
    if (len(prompts) != 32 or any(len(p) != 128 for p in prompts)
            or len(teacher) != 32
            or any(len(row) != 32 or any(type(t) is not int or not 0 <= t < vocab
                                         for t in row) for row in teacher)):
        raise ValueError("Invalid C32 prompt/teacher geometry")
    return teacher


@contextmanager
def nvtx(torch, label):
    torch.cuda.nvtx.range_push(label)
    try:
        yield
    finally:
        torch.cuda.nvtx.range_pop()


def wave(torch, executor, prompts, teacher, index):
    from isocline_infer.engine.batch import BatchItem
    states = []
    timings = []
    before = executor.decode_graphs.stats()
    try:
        for i in range(32):
            states.append(executor.create_request(f"trace-{index}-{i}"))
        for step in range(32):
            items = [BatchItem(s, prompts[i] if step == 0 else [teacher[step-1][i]])
                     for i,s in enumerate(states)]
            with nvtx(torch, "ISOCLINE_PROFILE_PREFILL" if step == 0 else "ISOCLINE_PROFILE_DECODE"):
                start = time.perf_counter()
                # The executor synchronizes before committing KV state.
                ids = executor.execute_batch(items, greedy=True)
                elapsed = (time.perf_counter()-start)*1000
            if ids.shape != (32,) or ids.dtype != torch.long:
                raise RuntimeError("Unexpected greedy output geometry")
            timings.append(elapsed)
        if any(s.length != 159 for s in states):
            raise RuntimeError("Unexpected KV history length")
        after = executor.decode_graphs.stats()
        result = dict(prefill_ms=timings[0],decode_step_ms=timings[1:],
                      decode_total_ms=sum(timings[1:]),decode_median_ms=statistics.median(timings[1:]),
                      captures=after["captures"]-before["captures"],
                      replays=after["replays"]-before["replays"],
                      greedy_replays=after["greedy_replays"]-before["greedy_replays"])
        if result["replays"]!=31 or result["greedy_replays"]!=31:
            raise RuntimeError("Expected 31 greedy CUDA Graph replays")
        return result
    finally:
        if not executor.failed:
            for state in states:
                if not state.closed:
                    executor.release_request(state)
            executor.clear_prefix_cache()
            executor.cache.allocator.check_invariants()
            if executor.cache.allocator.num_free != executor.cache.num_blocks:
                raise RuntimeError("KV blocks leaked")


def load_profile_model(torch, loader, model_path):
    # W8A8's cache signatures require version-tracked Parameters. no_grad
    # avoids autograd without constructing versionless inference tensors.
    # Explicitly disable inference mode even if the caller enabled it.
    with torch.inference_mode(False), torch.no_grad():
        return loader(model_path,weight_quantization="fp16").eval()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-path", type=Path, required=True)
    p.add_argument("--baseline-dir", type=Path, required=True)
    p.add_argument("--numerics-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--mode", choices=("off", "smooth_combined"), required=True)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--capture-nsys", action="store_true")
    a = p.parse_args()
    if sys.platform != "linux" or a.output.exists() or not 1<=a.repeats<=10:
        p.error("Linux, fresh output and 1-10 repeats required")
    configure_linux_threading()
    model_path = a.model_path.resolve(strict=True)
    manifest, prior, _ = baseline(a.baseline_dir, model_path)
    trial = select_trial(manifest,1)
    q = load(a.numerics_dir/"summary.json")
    teacher = load(a.numerics_dir/"teacher_tokens.json")
    from run_isocline_infer_v2 import plan,clean_environment
    settings = plan("small-fp16",model_path=model_path)["environment"]
    settings.update(overrides("reference_before" if a.mode=="off" else a.mode))
    env = clean_environment(os.environ,settings)
    os.environ.clear()
    os.environ.update(env)
    import torch
    from isocline_infer.models.tokenizer import Tokenizer
    from isocline_infer.models.weight_loader import load_model
    from isocline_infer.kernels.preload import preload_cuda_extensions
    from isocline_infer.engine.batch_executor import BatchedModelExecutor
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    runtime = dict(torch=str(torch.__version__),cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0),
                   capability=list(torch.cuda.get_device_capability(0)),transformers=version("transformers"))
    if runtime!=q["runtime"] or any(runtime[k]!=prior[k] for k in runtime):
        raise ValueError("Use original baseline environment")
    tok = Tokenizer(model_path)
    prompts = [list(tok.encode_chat(r["messages"])) for r in trial["requests"]]
    vocab = json.loads((model_path/"config.json").read_text())["vocab_size"]
    teacher_inputs(q,manifest,trial,prompts,teacher,model_path,vocab)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    meta = dict(schema=1,scope="offline fixed histories, warm greedy executor; not HTTP throughput",
                model=str(model_path),mode=a.mode,runtime=runtime,commit=subprocess.check_output(
                    ["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),teacher_commit=q["commit"],
                teacher_sha256=digest(teacher),workload_sha256=digest(manifest),capture_nsys=a.capture_nsys,
                prompt_ids_sha256=digest(prompts),complete=False,waves=[],gpu_before=gpu_snapshot())
    save(a.output,meta)
    try:
        model = load_profile_model(torch,load_model,model_path)
        if getattr(model,"w8a8_mode","off")!=a.mode:
            raise RuntimeError("Unexpected quantized model mode")
        if a.mode=="smooth_combined":
            actual=model.w8a8_calibration
            expected=q["results"]["smooth_combined"]["calibration"]
            if any(actual[k]!=expected[k] for k in ("calibration_sha256","alpha","projections","tokens")):
                raise ValueError("Calibration mismatch")
            meta["calibration"]=actual
        preload_cuda_extensions()
        ex = BatchedModelExecutor(model,num_blocks=1024,block_size=16)
        with torch.inference_mode():
            meta["warmup"]=wave(torch,ex,prompts,teacher,0)
            meta["gpu_after_warmup"]=gpu_snapshot()
            if a.capture_nsys:
                torch.cuda.profiler.start()
            try:
                for i in range(1,a.repeats+1):
                    row=wave(torch,ex,prompts,teacher,i)
                    if row["captures"]!=0:
                        raise RuntimeError("Measured wave unexpectedly captured graph")
                    meta["waves"].append(row)
                    print(json.dumps(row),flush=True)
                torch.cuda.synchronize()
            finally:
                if a.capture_nsys:
                    torch.cuda.profiler.stop()
            meta["final_stats"]=ex.memory_stats()
            meta["median_prefill_ms"]=statistics.median(w["prefill_ms"] for w in meta["waves"])
            meta["median_decode_total_ms"]=statistics.median(w["decode_total_ms"] for w in meta["waves"])
            meta["median_decode_step_ms"]=statistics.median(w["decode_median_ms"] for w in meta["waves"])
        meta["complete"]=True
    except Exception as e:
        meta["error"]=repr(e)
        raise
    finally:
        meta["gpu_after"]=gpu_snapshot()
        save(a.output,meta)


if __name__=="__main__":
    main()
