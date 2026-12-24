"""High-concurrency FP16 HTTP comparison on the owner RTX 3060 laptop.

Current experimental Isocline scheduler paths, same fixed workload across
engines. No production qualification or default config change.
"""
import argparse
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

from benchmarks.benchmark_cross_engine import MODEL,digest,save,workloads,compare_reports
from benchmarks.run_linux_fp16_comparison import (
    ROOT,PORT,configure_linux_threading,run_engine,
    command as old_command,capture_capacity)
from benchmarks.run_sglang_comparison import (
    command as old_sglang_command,capture_capacity as sglang_capacity,validate_report,load)
from benchmarks.run_linux_scheduler_budget import checkpoint_writer,measure_deltas

ISO=("isocline_reference","isocline_complete")
ENGINES=(*ISO,"vllm","sglang")
WIDTHS=(32,64,128,256)
BLOCK=16
BUDGET=2048
KV_BYTES=12288  # Qwen2.5-0.5B, 24 layers, 2 KV heads, D64, FP16 K and V
MIB=1024**2


def geometry(concurrency,length,cap):
    if (concurrency not in WIDTHS or not 128<=length<=384
            or not 1<=cap<=384 or length+cap>512):
        raise ValueError("Expected C32/64/128/256, prompt 128..384 and total <=512")
    # Size from the worst-case simultaneous live histories, not sampled
    # GPU usage. Allow a block of slack per admitted sequence.
    blocks=concurrency*((length+cap+BLOCK-1)//BLOCK+1)
    return dict(concurrency=concurrency,prompt_tokens=length,cap=cap,
                blocks=blocks,slots=blocks*BLOCK,token_budget=BUDGET,
                prefill_chunk=128,kv_mib=blocks*BLOCK*KV_BYTES/MIB)


def check_options(concurrencies,length,cap,requests,repeats,engines,sweeps):
    if (not concurrencies or sorted(set(concurrencies))!=list(concurrencies)
            or any(c not in WIDTHS for c in concurrencies)
            or max(concurrencies)>requests or requests>1024
            or not 1<=repeats<=3 or not 1<=sweeps<=2
            or not engines or len(set(engines))!=len(engines)
            or not set(engines)<=set(ENGINES)):
        raise ValueError("Use ascending unique concurrency, requests >= concurrency and <=1024, 1..3 repeats, 1..2 sweeps")
    return geometry(max(concurrencies),length,cap)


def replace_arg(cmd,flag,value):
    if cmd.count(flag)!=1:
        raise ValueError(f"Expected unique launcher flag: {flag}")
    cmd[cmd.index(flag)+1]=str(value)


def launch_command(engine,model,port,g,sglang_python=None,*,accumulation="off",flush_ms=0.,engine_process=False,step_trace=None,int8_gate_up=False,overlap=False,attention_loop="0"):
    if engine in ISO:
        extra=([] if accumulation=="off" else ["--fp16-accumulation",accumulation])+(
            [] if not flush_ms else ["--stream-flush-ms",str(flush_ms)])+(["--engine-process"] if engine_process else [])+(
            [] if step_trace is None else ["--step-trace",str(step_trace)])+(
            ["--int8-gate-up"] if int8_gate_up else [])+(["--overlap"] if overlap else [])+(
            ["--attention-loop",attention_loop] if attention_loop!="0" else [])
        return [sys.executable,"-u","-m","benchmarks.run_linux_high_concurrency_http",
                "--serve-profile",engine,"--model-path",str(model),"--port",str(port),
                "--concurrency",str(g["concurrency"]),"--length",str(g["prompt_tokens"]),
                "--cap",str(g["cap"]),*extra]
    if engine=="vllm":
        cmd=old_command("vllm",model,port)
        for flag,value in (("--max-num-seqs",g["concurrency"]),
                           ("--max-model-len",512),
                           ("--max-num-batched-tokens",g["token_budget"]),
                           ("--num-gpu-blocks-override",g["blocks"])):
            replace_arg(cmd,flag,value)
        return cmd
    if engine=="sglang" and sglang_python:
        cmd=old_sglang_command(sglang_python,model,port)
        for flag,value in (("--max-running-requests",g["concurrency"]),
                           ("--context-length",512),
                           ("--chunked-prefill-size",g["token_budget"]),
                           ("--max-prefill-tokens",g["token_budget"]),
                           ("--max-total-tokens",g["slots"]),
                           ("--cuda-graph-max-bs",g["concurrency"])):
            replace_arg(cmd,flag,value)
        return cmd
    raise ValueError("Unknown engine or missing SGLang environment")


def isocline_overrides(profile,g):
    if profile not in ISO:
        raise ValueError("Unknown Isocline profile")
    # Explicit FP16 settings mirror the tested dynamic scheduler. Never
    # inherit experimental quantization, exact fallback or decode RoPE.
    complete=profile=="isocline_complete"
    return dict(
        ISOCLINE_INFER_WEIGHT_QUANTIZATION="fp16",ISOCLINE_INFER_KV_CACHE_DTYPE="fp16",
        ISOCLINE_INFER_W8A8_MODE="off",ISOCLINE_INFER_W8A8_GRAPH_PLAN="",
        ISOCLINE_INFER_EXPERIMENTAL_DECODE="off",ISOCLINE_INFER_ATTENTION_PRECISION="legacy",
        ISOCLINE_INFER_NATIVE_PAGED_ATTENTION="0",ISOCLINE_INFER_NATIVE_PAGED_ATTENTION_D128="0",
        ISOCLINE_INFER_PREFILL_ATTENTION="reference",ISOCLINE_INFER_BATCH_PREFILL="off",
        ISOCLINE_INFER_NATIVE_RMSNORM="1",ISOCLINE_INFER_FUSED_RESIDUAL_RMSNORM="1",
        ISOCLINE_INFER_FUSED_SWIGLU="1",ISOCLINE_INFER_PACKED_QKV="0",
        ISOCLINE_INFER_BATCHED_GRAPH="1",ISOCLINE_INFER_PADDED_GRAPH="0",
        ISOCLINE_INFER_HIGH_CONCURRENCY_GRAPH="1",ISOCLINE_INFER_GRAPH_GREEDY="1",
        ISOCLINE_INFER_FUSED_GRAPH_METADATA="0",ISOCLINE_INFER_PACKED_BATCH_METADATA="1",
        ISOCLINE_INFER_COMPACT_DECODE_METADATA="1",ISOCLINE_INFER_VECTORIZED_DECODE="1",
        ISOCLINE_INFER_CHUNKED_DECODE="1",ISOCLINE_INFER_CHUNKED_DECODE_ALIGNMENT="1",
        ISOCLINE_INFER_COLD_PREFILL_GRAPH="0",ISOCLINE_INFER_REUSE_GRAPH_METADATA="1",
        ISOCLINE_INFER_MAX_CONTEXT_PADDING_RATIO="2.0",ISOCLINE_INFER_GRAPH_MAX_CONTEXT="512",
        # Nine row counts by four context widths, sharing one memory pool.
        ISOCLINE_INFER_MAX_DECODE_GRAPHS="36" if complete else "6",
        ISOCLINE_INFER_SHARED_GRAPH_MEMORY="1" if complete else "0",
        ISOCLINE_INFER_WARMUP="1" if complete else "0",
        ISOCLINE_INFER_BLOCK_TABLE_ANY_LENGTHS="1" if complete else "0",
        ISOCLINE_INFER_PROFILE="0",ISOCLINE_INFER_GRAPH_PROFILE="0",
        ISOCLINE_INFER_IDLE_COALESCE_MS="0",ISOCLINE_INFER_BLOCK_TABLE_GQA="1",
        ISOCLINE_INFER_BLOCK_TABLE_GQA_GRAPH="1",
        ISOCLINE_INFER_EXPERIMENTAL_RAGGED_BLOCK_GRAPH="1",
        ISOCLINE_INFER_EXPERIMENTAL_DYNAMIC_BLOCK_GRAPH="1",
        ISOCLINE_INFER_EXPERIMENTAL_DYNAMIC_EAGER_FALLBACK="1",
        ISOCLINE_INFER_EXPERIMENTAL_DECODE_ISOLATION="0",
        ISOCLINE_INFER_EXPERIMENTAL_MIXED_BLOCK_GQA="1",
        ISOCLINE_INFER_EXPERIMENTAL_MIXED_PREFILL="1",
        ISOCLINE_INFER_EXPERIMENTAL_EXTENDED_PREFILL="1",
        ISOCLINE_INFER_EXPERIMENTAL_PREFILL_ROPE="fused",
        ISOCLINE_INFER_EXPERIMENTAL_GRAPH_COVERAGE="complete" if complete else "off",
        ISOCLINE_INFER_EXPERIMENTAL_EXACT_FALLBACK_GRAPHS="0",
        ISOCLINE_INFER_EXPERIMENTAL_DECODE_ROPE="off")


def serve_iso(profile,model,port,g,accumulation="off",flush_ms=0.,engine_process=False,step_trace="",int8_gate_up=False,overlap=False,attention_loop="0"):
    from run_isocline_infer_v2 import plan,serve
    p=plan("small-fp16",model_path=model,port=port)
    p["config"].update(num_blocks=g["blocks"],block_size=BLOCK,
        max_running_requests=g["concurrency"],max_pending_requests=2*g["concurrency"],
        max_batched_tokens=g["token_budget"],prefill_chunk_size=g["prefill_chunk"],
        max_prompt_tokens=g["prompt_tokens"],max_output_tokens=g["cap"],
        max_stream_buffer=max(64,g["cap"]+4),request_timeout_seconds=180.,
        enable_prefix_cache=False)
    p["environment"].update(isocline_overrides(profile,g))
    p["environment"].update(ISOCLINE_INFER_FP16_ACCUMULATION=accumulation,
                            ISOCLINE_INFER_STREAM_FLUSH_MS=str(flush_ms),
                            ISOCLINE_INFER_STEP_TRACE=step_trace or "",
                            ISOCLINE_INFER_INT8_GATE_UP=str(int(int8_gate_up)),
                            ISOCLINE_INFER_OVERLAP=str(int(overlap)),
                            ISOCLINE_INFER_BLOCK_GQA_LOOP=attention_loop)
    p["engine_process"]=engine_process
    print(json.dumps(p,indent=2),flush=True)
    serve(p)


def iso_wave_metrics(snapshots,report,g):
    rows=measure_deltas(snapshots,report)
    by_case={(s["case"],s["phase"]):s["metrics"]["scheduler"] for s in snapshots}
    by_trial={t["id"]:t for t in report["runs"]}
    for row in rows:
        a,b=(by_case[(row["case"],p)] for p in ("after_warmup","after_measured"))
        ka,kb=a["kv"],b["kv"]
        graph=kb["decode_graphs"]
        if (not graph["dynamic_block_graph_enabled"] or not graph["block_table_graph_enabled"]
                or graph["exact_fallback_capacity"]!=0 or b["decode_isolation_enabled"]
                or kb["free_blocks"]!=g["blocks"] or kb["used_physical_blocks"]!=0
                or row["preemptions"]):
            raise ValueError("Unexpected activation, KV capacity, leak or preemption")
        def diff(key):
            v=kb["packed_batch_metadata"][key]-ka["packed_batch_metadata"][key]
            if v<0:raise ValueError("Metadata counter decreased")
            return v
        prefill=diff("mixed_prefill_tokens")
        steps=diff("mixed_prefill_builds")
        t=by_trial[row["case"]]
        if not (0<=prefill<=t["summary"]["input_tokens"] and 0<=steps<=row["iterations"]):
            raise ValueError("Invalid native prefill counters")
        direct=graph["block_table_graph_replays"]-ka["decode_graphs"]["block_table_graph_replays"]
        if not 0<=direct<=row["graph_replays"]:
            raise ValueError("Invalid direct graph counter")
        row.update(direct_graph_replays=direct,native_prefill_tokens=prefill,
                   native_prefill_steps=steps,native_prefill_fraction=prefill/t["summary"]["input_tokens"],
                   native_prefill_activated=prefill>0,peak_running_so_far=b["peak_running_requests"],
                   mean_scheduled_requests=(b["mean_batch_requests"]*b["iterations"]-
                      a["mean_batch_requests"]*a["iterations"])/row["iterations"])
    return rows


def compare_sweep(reports,records,g):
    # Per-pair gates avoid hiding good pairs because another server failed
    # startup or reached an early EOS. All budget, speed and latency evidence
    # remains separate from release quality.
    out={}
    successful=[e for e in ENGINES if e in reports and reports[e].get("complete")]
    cap={r["engine"]:r.get("capacity",{}) for r in records if r.get("complete")}
    for i,a in enumerate(successful):
        for b in successful[i+1:]:
            rows=compare_reports({a:reports[a],b:reports[b]})
            for row in rows:
                row["capacity_matched"]=all(cap.get(e,{}).get("verified") is True
                    and cap[e].get("observed_slots")==g["slots"] for e in (a,b))
                row["comparison_scope"]="capacity_and_workload_matched" if row["capacity_matched"] else "workload_matched_only"
                row["production_qualified"]=False
                for e in (a,b):
                    runs=[t["summary"] for t in reports[e]["runs"]
                        if (t["prompt_tokens"],t["concurrency"],t["cap"])==
                            (row["prompt_tokens"],row["concurrency"],row["cap"])]
                    for key,field in (("median_ttft_p95_ms","ttft"),("median_tpot_p95_ms","post_first_per_token")):
                        vals=[r[field]["p95_ms"] for r in runs if r.get(field)]
                        row["engines"][e][key]=statistics.median(vals) if vals else None
                if row["fixed_budget_qualified"]:
                    row["second_over_first"]=row["engines"][b]["median_actual_output_tps"]/row["engines"][a]["median_actual_output_tps"]
                if a in ISO and b in ISO:
                    ids=lambda e:{t["id"]:t for t in reports[e]["runs"]
                        if t["concurrency"]==row["concurrency"]}
                    ar,br=ids(a),ids(b)
                    if ar.keys()!=br.keys():raise ValueError("Unexpected trial mismatch")
                    matches=total=0
                    for k in ar:
                        aa,bb=ar[k]["rows"],br[k]["rows"]
                        if len(aa)!=len(bb) or any(x["index"]!=y["index"] for x,y in zip(aa,bb)):
                            raise ValueError("Request index mismatch")
                        total+=len(aa)
                        matches+=sum(x.get("text_sha256") is not None and
                            x.get("text_sha256")==y.get("text_sha256") for x,y in zip(aa,bb))
                    row["rendered_text_equal_requests"]=matches
                    row["rendered_text_total_requests"]=total
            out[f"{b}_vs_{a}"]=rows
    return out


def gpu_peak(folder):
    import csv
    with (folder/"gpu_samples.csv").open() as f:
        rows=list(csv.DictReader(f))
    fields=("memory_used_MiB","temperature_C","power_W","sm_clock_MHz")
    vals={k:[] for k in fields}
    for row in rows:
        for k in fields:
            try:
                v=float(row[k])
            except (ValueError,TypeError,KeyError):
                continue
            if math.isfinite(v):vals[k].append(v)
    return {"sample_count":len(rows),**{k:max(v) if v else None for k,v in vals.items()}}


def probe(python,env,package=None):
    code="""import json,torch
from importlib.metadata import version
r=dict(torch=str(torch.__version__),cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0),
capability=list(torch.cuda.get_device_capability(0)),transformers=version("transformers"),
free_mib=torch.cuda.mem_get_info()[0]/(1024**2),total_mib=torch.cuda.mem_get_info()[1]/(1024**2),
fp16_accumulation_flag_available=hasattr(torch.backends.cuda.matmul,"allow_fp16_accumulation"))
"""
    if package:code+=f"r[{package!r}]=version({package!r})\n"
    code+="print(json.dumps(r))"
    r=json.loads(subprocess.check_output([str(python),"-c",code],text=True,env=env,timeout=120))
    if r["capability"]!=[8,6] or r["gpu"]!="NVIDIA GeForce RTX 3060 Laptop GPU":
        raise ValueError("Expected owner RTX 3060 Laptop SM86")
    return r


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-path",type=Path,required=True)
    p.add_argument("--output-dir",type=Path)
    p.add_argument("--sglang-python",type=Path)
    p.add_argument("--port",type=int,default=PORT)
    p.add_argument("--concurrency",nargs="+",type=int,default=list(WIDTHS))
    p.add_argument("--length",type=int,default=128)
    p.add_argument("--cap",type=int,default=32)
    p.add_argument("--requests",type=int,default=256)
    p.add_argument("--repeats",type=int,default=2)
    p.add_argument("--sweeps",type=int,default=1)
    p.add_argument("--engines",nargs="+",choices=ENGINES,default=list(ENGINES))
    p.add_argument("--startup-timeout",type=float,default=1200)
    p.add_argument("--cooldown-seconds",type=float,default=10)
    p.add_argument("--fp16-accumulation",choices=("off","gate_up","attention","head","all"),default="off",
                   help="Isocline only; run the accumulation ablation for quality first")
    p.add_argument("--stream-flush-ms",type=float,default=0.,help="Isocline only; 0 writes every token")
    p.add_argument("--engine-process",action="store_true",help="Isocline only; run the engine apart from HTTP")
    p.add_argument("--step-trace",nargs="?",const="1",default="",help="Isocline only; time every engine step")
    p.add_argument("--int8-gate-up",action="store_true",help="Isocline only; INT8 MLP gate/up for prompts and decode")
    p.add_argument("--overlap",action="store_true",help="Isocline only; queue the next step while the GPU runs this one")
    p.add_argument("--attention-loop",choices=("0","32x4","64x4","64x8","128x4","128x8"),default="0",
                   help="Isocline only; tokens per piece x warps, see run_linux_attention_loop")
    p.add_argument("--serve-profile",choices=ISO,help=argparse.SUPPRESS)
    a=p.parse_args()
    if sys.platform!="linux":p.error("Linux only")
    configure_linux_threading()
    if a.serve_profile:
        if len(a.concurrency)!=1:p.error("One server concurrency required")
        serve_iso(a.serve_profile,a.model_path,a.port,geometry(a.concurrency[0],a.length,a.cap),
                  a.fp16_accumulation,a.stream_flush_ms,a.engine_process,a.step_trace,a.int8_gate_up,a.overlap,a.attention_loop)
        return
    try:
        g=check_options(a.concurrency,a.length,a.cap,a.requests,a.repeats,a.engines,a.sweeps)
    except ValueError as e:p.error(str(e))
    if not a.output_dir or a.output_dir.exists() or not 1<=a.port<=65535 or a.startup_timeout<=0 or a.cooldown_seconds<0:
        p.error("Fresh output directory, valid port, timeouts required")
    model=a.model_path.resolve(strict=True)
    # No live CUDA context in the client. Offline model snapshot for all.
    env=dict(os.environ,HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
    env.pop("CUDA_LAUNCH_BLOCKING",None)
    runtimes={"client":probe(sys.executable,env,"vllm" if "vllm" in a.engines else None)}
    # Bound the admission estimate before loading the model: KV pool, graph
    # scratch, FP16 and INT8 weights, and workspace. This is not a guarantee against other
    # processes or graph-workspace peaks. Keep fixed request geometry.
    g["estimated_isocline_startup_mib"]=g["kv_mib"]+24+1200+200+1536
    if any(e in ISO for e in a.engines) and g["estimated_isocline_startup_mib"]>runtimes["client"]["free_mib"]:
        p.error("Conservative Isocline VRAM admission failed; explicitly choose lower concurrency or context")
    if "vllm" in a.engines and runtimes["client"]["vllm"]!="0.9.1":
        p.error("This launcher is for the previously validated vLLM 0.9.1")
    sgl_env=None
    if "sglang" in a.engines:
        if not a.sglang_python or not a.sglang_python.is_file() or a.sglang_python.resolve()==Path(sys.executable).resolve():
            p.error("Use the separate previously validated SGLang environment")
        sgl_env=dict(env,PATH=str(a.sglang_python.parent)+os.pathsep+env.get("PATH",""),
                     CONDA_PREFIX=str(a.sglang_python.parent.parent))
        runtimes["sglang"]=probe(a.sglang_python,sgl_env,"sglang")
        if runtimes["sglang"]["sglang"]!="0.4.9.post6":p.error("Expected SGLang 0.4.9.post6")
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(str(model),local_files_only=True)
    manifest=dict(schema=1,model_snapshot=model.name,model=MODEL,
                  cases=workloads(tok,[a.length],a.concurrency,a.requests,a.repeats,a.cap))
    a.output_dir.mkdir(parents=True)
    save(a.output_dir/"workload.json",manifest)
    meta=dict(complete=False,production_qualified=False,model=str(model),
        commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
        geometry=g,fp16_accumulation=a.fp16_accumulation,stream_flush_ms=a.stream_flush_ms,engine_process=a.engine_process,int8_gate_up=a.int8_gate_up,overlap=a.overlap,attention_loop=a.attention_loop,workload_sha256=digest(manifest),runtimes=runtimes,sweeps=[])
    def persist():save(a.output_dir/"summary.json",meta)
    persist()
    for i in range(a.sweeps):
        order=list(a.engines if i==0 else reversed(a.engines))
        record=dict(order=order,records=[],wave_metrics={},comparisons={})
        meta["sweeps"].append(record)
        reports={}
        for engine in order:
            folder=a.output_dir/f"sweep_{i+1}"/engine
            folder.parent.mkdir(exist_ok=True)
            print("HTTP_ENGINE",i+1,engine,g,flush=True)
            try:
                result=run_engine(engine,model,a.port,folder,manifest,a.startup_timeout,
                    launch_command=launch_command(engine,model,a.port,g,a.sglang_python,
                        accumulation=a.fp16_accumulation,flush_ms=a.stream_flush_ms,engine_process=a.engine_process,
                        step_trace=(folder/"steps.jsonl").resolve() if a.step_trace else None,
                        int8_gate_up=a.int8_gate_up,overlap=a.overlap,attention_loop=a.attention_loop),
                    launch_env=sgl_env if engine=="sglang" else env,
                    capacity_reader=sglang_capacity if engine=="sglang" else capture_capacity,
                    checkpoint=checkpoint_writer(a.port,folder/"case_metrics.json") if engine in ISO else None)
                q=load(folder/"report.json")
                validate_report(q,manifest)
                if engine in ISO:
                    record["wave_metrics"][engine]=iso_wave_metrics(load(folder/"case_metrics.json"),q,g)
                result["sampled_gpu_peak"]=gpu_peak(folder)
                reports[engine]=q
            except Exception as e:
                # Continue independent engines at identical settings. Never
                # silently lower concurrency or change the workload on failure.
                result=dict(engine=engine,complete=False,error=repr(e))
                print("HTTP_ENGINE_FAILED",engine,repr(e),flush=True)
            record["records"].append(result)
            persist()
            time.sleep(a.cooldown_seconds)
        record["comparisons"]=compare_sweep(reports,record["records"],g)
        persist()
        print("HTTP_SWEEP",i+1,json.dumps(record["comparisons"]),flush=True)
    meta["complete"]=all(r.get("complete") for s in meta["sweeps"] for r in s["records"])
    meta["all_fixed_budget"]=meta["complete"] and all(r.get("all_fixed_budget") for s in meta["sweeps"] for r in s["records"])
    persist()
    if not meta["all_fixed_budget"]:raise SystemExit("Some engines or fixed budgets failed; see saved evidence")


if __name__=="__main__":
    main()
