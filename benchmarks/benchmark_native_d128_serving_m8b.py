"""Exact-token HTTP serving A/B for qualified 1.5B D128 candidate.

This benchmark adds a *local-only* audit endpoint to its child server, not
to the normal Isocline Infer app. Both arms run identical FP32 attention policy,
FP16 KV and streaming INT4 weights; only the D128 flag differs.
"""
import argparse
import asyncio
from collections import OrderedDict
import copy
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import threading
import time

MODULE="benchmarks.benchmark_native_d128_serving_m8b"
CAP=16
BLOCKS=384
# Original cases plus held-out mid/long prompts and a mixed arrival wave.
CASES={
    "original_short_c1":("original_short",),
    "original_long_c1":("original_long",),
    "original_long_c4":("original_long",)*4,
    "holdout_short_c4":("holdout_short",)*4,
    "holdout_mid_c1":("holdout_mid",),
    "holdout_long_c4":("holdout_long",)*4,
    "holdout_mixed_c4":("holdout_short","holdout_long","holdout_mid","holdout_short"),
}
KINDS={
    "original_short":(1,511),"original_long":(1025,1400),
    "holdout_short":(1,511),"holdout_mid":(513,1020),
    "holdout_long":(1025,1400),
}
HOLDOUT_PARAGRAPH=("A cache entry maps an identifier to a stored value. A lookup may succeed "
                   "or miss. Eviction frees capacity for new entries. A worker should keep "
                   "its ownership rules explicit and measure latency separately from throughput. ")
HOLDOUT_QUESTIONS=(
    "Describe the trade-offs between FIFO and LRU cache eviction with examples.",
    "Explain cache locality and why it matters for applications with many requests.",
    "Discuss the relationship between capacity, concurrency, and response latency.",
    "Explain how to test that a cache correctly invalidates stale values.",
)


def build_prompt(kind,i,repeat=0):
    if kind.startswith("original"):
        from benchmarks.benchmark_long_graph_serving_m7b import prompt
        return prompt("short_c1" if kind=="original_short" else "long_c4",i)
    question=HOLDOUT_QUESTIONS[i%len(HOLDOUT_QUESTIONS)]+(
        " Write a detailed technical explanation in complete sentences with several examples.")
    if kind=="holdout_short":return question
    if kind not in ("holdout_mid","holdout_long"):raise ValueError("Unknown prompt kind")
    if repeat<1:raise ValueError("A resolved repeat count is required for the long holdout")
    return HOLDOUT_PARAGRAPH*repeat+question


def resolve_prompt(tokenizer,kind,i):
    """Fit held-out contexts using the actual tokenizer, not an estimate."""
    def tokens(n):
        return list(tokenizer.encode_chat([{"role":"user","content":build_prompt(kind,i,n)}]))
    if kind not in ("holdout_mid","holdout_long"):
        return 0,tokens(0)
    target=800 if kind=="holdout_mid" else 1180
    lo,hi=1,100
    while lo<hi:
        mid=(lo+hi)//2
        if len(tokens(mid))<target:lo=mid+1
        else:hi=mid
    return lo,tokens(lo)


def emit(**value):
    print(json.dumps(value,allow_nan=False),flush=True)


def write(path,value):
    Path(path).write_text(json.dumps(value,indent=2,allow_nan=False),encoding="utf-8")


def capture_label(entry):
    return f"{entry.valid.shape[0]}x{entry.valid.shape[1]}"+(":greedy" if entry.greedy else "")


def check_capture_delta(native,layers,delta):
    """M7B capture runs 2 warmups plus exactly one captured forward."""
    expected=3*layers if native else 0
    if type(delta) is not int or delta!=expected:
        raise RuntimeError(f"Unexpected native D128 dispatch count: {delta}; expected {expected}")
    return expected


def audited_replays(keys,records,native,layers):
    """Only credit graph replay keys for proven backend-specific captures."""
    total=0
    for key,n in keys.items():
        if type(n) is not int or n<0:raise RuntimeError("Invalid graph replay count")
        if not n:continue
        rec=records.get(key)
        if rec is None or rec.get("backend")!=("d128" if native else "reference"):
            raise RuntimeError(f"Missing/mismatched capture audit for replay {key}")
        check_capture_delta(native,layers,rec["dispatch_delta"])
        if not key.endswith(":greedy"):raise RuntimeError("Expected HTTP greedy graphs")
        total+=n
    return total


def geometry(cfg):
    # Conservative: only the tested 1.5B geometry. No 3B native promotion.
    return (cfg.num_hidden_layers,cfg.hidden_size,cfg.num_attention_heads,
            cfg.num_key_value_heads,cfg.head_dim)


def serve(a):
    import torch
    import uvicorn
    from isocline_infer.config import ModelConfig
    from isocline_infer.server.app import create_app
    from isocline_infer.server.config import ServerConfig
    from isocline_infer.server.worker import InferenceWorker
    from isocline_infer.models.int4_native_model import NativeInt4Linear
    from isocline_infer.models.native_decode import d128_dispatch_calls
    from benchmarks.benchmark_attention_precision_m7a1 import packed_run
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    cfg=ModelConfig.from_pretrained(a.model)
    if geometry(cfg)!=(28,1536,12,2,128):
        raise RuntimeError(f"M8B supports only tested Qwen2.5-1.5B model geometry; got {geometry(cfg)}")
    native=a.arm=="native2048"
    if os.environ.get("ISOCLINE_INFER_ATTENTION_PRECISION")!="fp32" or (
        os.environ.get("ISOCLINE_INFER_NATIVE_PAGED_ATTENTION_D128","0")!=str(int(native))):
        raise RuntimeError("Benchmark child environment mismatch")
    if int(os.environ["ISOCLINE_INFER_GRAPH_MAX_CONTEXT"])!=(512 if a.arm=="reference512" else 2048):
        raise RuntimeError("Wrong graph limit")

    class AuditedWorker(InferenceWorker):
        def __init__(self,config):
            super().__init__(config)
            self.audit_lock=threading.Lock()
            self.captures_audit={}
            self.completed_audit=OrderedDict()
            self.startup_audit=None

        def _initialize(self):
            super()._initialize()
            count=sum(isinstance(m,NativeInt4Linear) for m in self.model.modules())
            if count!=7*cfg.num_hidden_layers:
                raise RuntimeError(f"Expected fully native streaming INT4 model; got {count}")
            graphs=self.executor.decode_graphs
            if graphs is None:raise RuntimeError("CUDA Graph backend not enabled")
            # Instrument the known M7B capture implementation. Count host
            # dispatches around each complete capture, not replays. All three
            # forwards must route through the selected kernel at every layer.
            old_capture=graphs._capture
            def capture(entry):
                key=capture_label(entry)
                before=d128_dispatch_calls()
                old_capture(entry)
                delta=d128_dispatch_calls()-before
                check_capture_delta(native,cfg.num_hidden_layers,delta)
                with self.audit_lock:
                    if key in self.captures_audit:raise RuntimeError("Unexpected repeated capture")
                    self.captures_audit[key]=dict(backend="d128" if native else "reference",
                                                 dispatch_delta=delta)
            graphs._capture=capture

            lengths={}
            repetitions={}
            prompts={}
            for case,kinds in CASES.items():
                resolved=[resolve_prompt(self.tokenizer,k,i) for i,k in enumerate(kinds)]
                ids=[p for _,p in resolved]
                repetitions[case]=[n for n,_ in resolved]
                if sum((len(p)+CAP+15)//16 for p in ids)>BLOCKS:
                    raise RuntimeError(f"{case}: prompt lengths exceed KV block budget")
                for kind,p in zip(kinds,ids):
                    low,high=KINDS[kind]
                    if not low<=len(p)<=high:
                        raise RuntimeError(f"{kind}: prompt has {len(p)} tokens, expected {low}..{high}; adjust held-out repetition count")
                lengths[case]=list(map(len,ids));prompts[case]=ids
            # Same full-token logits preflight as M7A1; in the native arm
            # actual D128 capture is audited. Exclude from HTTP timing.
            with torch.inference_mode():
                result=packed_run(self.executor,prompts["original_long_c1"],self.tokenizer,max_new=8)
                if not result["passed"]:raise RuntimeError("Finite-logit preflight failed")
                stat=graphs.stats()
                if a.arm!="reference512" and not any(
                        k.endswith("x2048") and v>0 for k,v in stat["replays_by_key"].items()):
                    raise RuntimeError("No preflight long graph replay")
                self.startup_audit=dict(preflight=result,prompt_lengths=lengths,
                      repetitions=repetitions,layers=cfg.num_hidden_layers,gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
                      graph=stat,arm=a.arm,captures=copy.deepcopy(self.captures_audit))
            write(a.preflight,self.startup_audit)

        def _finish(self,handle,result=None,error=None):
            # Capture exact output IDs before future resolution. This is a
            # benchmark-local diagnostic; normal API schemas are untouched.
            if result is not None and error is None:
                record=dict(token_ids=list(result.token_ids),prompt_tokens=result.prompt_tokens,
                            finish_reason=result.finish_reason)
                with self.audit_lock:
                    self.completed_audit[result.request_id]=record
                    # Bounded storage; client fetches each wave immediately.
                    while len(self.completed_audit)>256:self.completed_audit.popitem(last=False)
            return super()._finish(handle,result=result,error=error)

        def audit(self):
            with self.audit_lock:
                return dict(captures=copy.deepcopy(self.captures_audit),
                            completed=copy.deepcopy(self.completed_audit),
                            layers=cfg.num_hidden_layers,arm=a.arm,
                            native_dispatch_calls=d128_dispatch_calls())

    server=ServerConfig(model_path=a.model,model_name=a.name,host="127.0.0.1",port=a.port,
                        num_blocks=BLOCKS,block_size=16,max_running_requests=4,
                        max_batched_tokens=256,prefill_chunk_size=128,max_prompt_tokens=2048,
                        max_output_tokens=64,enable_prefix_cache=False,request_timeout_seconds=180)
    app=create_app(server,worker_factory=AuditedWorker)
    @app.get("/__m8b/audit",include_in_schema=False)
    async def audit():
        return app.state.worker.audit()
    uvicorn.run(app,host=server.host,port=server.port,log_level="warning",access_log=False)


def graph(m):
    return m["scheduler"]["kv"]["decode_graphs"]


def signature(rows):
    """Exact server token IDs, decoded SSE text and usage; ignore random IDs/timing."""
    return [(r["index"],r["prompt_tokens"],r["tokens"],r["finish_reason"],
             tuple(r["token_ids"]),r["text"]) for r in sorted(rows,key=lambda x:x["index"])]


def first_difference(expected,actual):
    if len(expected)!=len(actual):return dict(reason="row_count")
    for ref,got in zip(expected,actual):
        if ref==got:continue
        first=next((i for i,(a,b) in enumerate(zip(ref[4],got[4])) if a!=b),None)
        if first is None and len(ref[4])!=len(got[4]):first=min(len(ref[4]),len(got[4]))
        return dict(index=ref[0],actual_index=got[0],first_token_difference=first,
                    reference_token_ids=list(ref[4]),actual_token_ids=list(got[4]),
                    reference_text=ref[5],actual_text=got[5],
                    reference_usage=list(ref[1:4]),actual_usage=list(got[1:4]))
    return None


def compare_case(base,candidate,preflight_parity,*,need_native=True,required_width=None):
    ref=signature(base["warmup"]["requests"])
    issues=[]
    for arm,data in (("reference",base),("candidate",candidate)):
        for group,items in (("warmup",[data["warmup"]]),("trial",data["trials"]),
                            ("capture_excluded",data["capture_excluded"])):
            for i,row in enumerate(items):
                diff=first_difference(ref,signature(row["requests"]))
                if diff:issues.append(dict(arm=arm,group=group,trial=i,**diff))
    trials=base["trials"]+candidate["trials"]
    budget=bool(trials) and all(t["full_token_budget"] for t in trials)
    counts_ok=base["complete"] and candidate["complete"]
    no_capture=bool(trials) and all(t["graph"]["captures"]==0 for t in trials)
    proven=sum(t["graph"]["native_replays"] for t in candidate["trials"])
    candidate_graph_replays=sum(t["graph"]["replays"] for t in candidate["trials"])
    reference_graph_replays=sum(t["graph"]["replays"] for t in base["trials"])
    def width_replays(arm,width):
        return sum(n for t in arm["trials"] for k,n in t["graph"]["keys"].items()
                   if k.endswith(f"x{width}:greedy"))
    candidate_width_replays=width_replays(candidate,required_width) if required_width else None
    reference_width_replays=width_replays(base,required_width) if required_width else None
    coverage=(proven>0 and reference_graph_replays>0) if need_native else candidate_graph_replays>0
    if required_width:
        coverage=coverage and candidate_width_replays>0 and (not need_native or reference_width_replays>0)
    quality=bool(preflight_parity and not issues)
    comparable=bool(quality and budget and counts_ok and no_capture and coverage)
    row=dict(exact_output_parity=not issues,preflight_parity=bool(preflight_parity),
             quality_pass=quality,full_token_budget=budget,capture_free=no_capture,
             complete=bool(counts_ok),native_replays=proven,comparable=comparable,
             required_width=required_width,reference_width_replays=reference_width_replays,
             candidate_width_replays=candidate_width_replays,
             reference_graph_replays=reference_graph_replays,candidate_graph_replays=candidate_graph_replays,
             first_differences=issues[:8],difference_count=len(issues))
    for label,arm in (("reference",base),("candidate",candidate)):
        rs=arm["trials"]
        row[label]={k:statistics.median(t[k] for t in rs) if rs else None
                    for k in ("aggregate_tps","ttft_p50_s","completion_p50_s")}
        row[label]["peak_allocated_mib"]=max((t["graph"]["memory"]["peak_allocated_mib"] for t in rs),default=None)
        row[label]["peak_reserved_mib"]=max((t["graph"]["memory"]["peak_reserved_mib"] for t in rs),default=None)
        row[label]["greedy_rows"]=sum(t["graph"]["greedy_rows"] for t in rs)
    row["speedup"]=row["candidate"]["aggregate_tps"]/row["reference"]["aggregate_tps"] if comparable else None
    return row


async def http_cases(port,name,arm,repeats,selected,lengths,repetitions):
    import httpx
    from benchmarks.benchmark_long_graph_serving_m7b import diff_graph
    native=arm=="native2048"
    limit=512 if arm=="reference512" else 2048
    async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}",timeout=200,
             limits=httpx.Limits(max_connections=8,max_keepalive_connections=8),trust_env=False) as client:
        async def get(path):
            r=await client.get(path);r.raise_for_status();return r.json()
        async def idle():
            for _ in range(100):
                m=await get("/metrics")
                if m.get("fatal_error") or not m["ready"]:raise RuntimeError("Worker failed")
                if m["outstanding_requests"]==0 and m["scheduler"]["kv"]["free_blocks"]==BLOCKS:
                    return m
                await asyncio.sleep(.1)
            raise RuntimeError("Worker not idle or KV blocks leaked")

        async def request(case,kind,i):
            body=dict(model=name,messages=[dict(role="user",content=build_prompt(kind,i,repetitions[case][i]))],
                      temperature=0,max_tokens=CAP,stream=True,stream_options={"include_usage":True})
            sent=time.perf_counter();first=None;chunks=[];usage=None;finish=None;done=False;rid=None
            async with client.stream("POST","/v1/chat/completions",json=body) as r:
                r.raise_for_status()
                rid=r.headers.get("X-Request-ID")
                if not rid:raise RuntimeError("Missing request ID header")
                async for line in r.aiter_lines():
                    if not line.startswith("data:"):continue
                    payload=line[5:].strip()
                    if payload=="[DONE]":done=True;break
                    obj=json.loads(payload)
                    if "error" in obj:raise RuntimeError(obj["error"])
                    if obj.get("id")!=rid:raise RuntimeError("SSE request ID mismatch")
                    if obj.get("usage") is not None:usage=obj["usage"]
                    for choice in obj.get("choices",[]):
                        content=choice.get("delta",{}).get("content")
                        if content:
                            if first is None:first=time.perf_counter()-sent
                            chunks.append(content)
                        if choice.get("finish_reason"):finish=choice["finish_reason"]
            if not done or first is None or usage is None or finish is None:
                raise RuntimeError("Incomplete SSE response")
            if usage["prompt_tokens"]!=lengths[case][i] or not 0<usage["completion_tokens"]<=CAP:
                raise RuntimeError(f"Unexpected token usage: {usage}, case={case}")
            return dict(index=i,request_id=rid,prompt_tokens=usage["prompt_tokens"],
                        tokens=usage["completion_tokens"],finish_reason=finish,text="".join(chunks),
                        ttft_s=first,completion_s=time.perf_counter()-sent)

        async def wave(case):
            kinds=CASES[case]
            before=await idle()
            start=time.perf_counter()
            rows=await asyncio.gather(*(request(case,k,i) for i,k in enumerate(kinds)))
            elapsed=time.perf_counter()-start
            after=await idle()
            audit=await get("/__m8b/audit")
            if audit["arm"]!=arm or audit["layers"]!=28:raise RuntimeError("Audit arm mismatch")
            if graph(after)["context_buckets"][-1]!=limit:raise RuntimeError("Graph limit mismatch")
            for row in rows:
                rec=audit["completed"].get(row["request_id"])
                if rec is None or rec["prompt_tokens"]!=row["prompt_tokens"] or (
                    len(rec["token_ids"])!=row["tokens"] or rec["finish_reason"]!=row["finish_reason"]):
                    raise RuntimeError("HTTP usage does not match server-generated token history")
                row["token_ids"]=rec["token_ids"]
            g=diff_graph(before,after)
            total=audited_replays(g["keys"],audit["captures"],native,audit["layers"])
            if total!=g["greedy_replays"] or total!=g["replays"]:
                raise RuntimeError("HTTP graph replay counts not fully audited")
            g["native_replays"]=total if native else 0
            g["greedy_rows"]=graph(after)["greedy_rows"]-graph(before)["greedy_rows"]
            g["capture_audit"]=audit["captures"]
            return dict(case=case,concurrency=len(kinds),elapsed_s=elapsed,requests=rows,
                        aggregate_tps=sum(r["tokens"] for r in rows)/elapsed,
                        full_token_budget=all(r["tokens"]==CAP for r in rows),
                        ttft_p50_s=statistics.median(r["ttft_s"] for r in rows),
                        completion_p50_s=statistics.median(r["completion_s"] for r in rows),graph=g)
        results={}
        for case in selected:
            warm=await wave(case)
            emit(stage="warmup",arm=arm,case=case,graph=warm["graph"])
            trials=[];excluded=[]
            for _ in range(repeats+3):
                row=await wave(case)
                if row["graph"]["captures"]:
                    excluded.append(row);emit(stage="capture_excluded",arm=arm,**row);continue
                trials.append(row);emit(stage="timed",arm=arm,**row)
                if len(trials)==repeats:break
            results[case]=dict(warmup=warm,trials=trials,capture_excluded=excluded,
                               complete=len(trials)==repeats)
        return results


def run_arm(a,arm,folder,selected):
    from benchmarks.benchmark_long_graph_serving_m7b import child_env
    from benchmarks.benchmark_precision_serving import idle_port,wait_ready,stop_child
    if not idle_port(a.port):raise RuntimeError(f"Port {a.port} occupied")
    folder.mkdir()
    preflight=folder/"preflight.json"
    limit=512 if arm=="reference512" else 2048
    env=child_env(a.profile,limit,"fp32")
    # Enough bounded slots for the original + held-out 64, 128, 1024 and
    # 2048 graph shapes. Benchmark setting only; not the production default.
    env.update(ISOCLINE_INFER_NATIVE_PAGED_ATTENTION_D128="1" if arm=="native2048" else "0",
               ISOCLINE_INFER_MAX_DECODE_GRAPHS="16")
    name="qwen2.5-1.5b"
    command=[sys.executable,"-u","-m",MODULE,"--serve","--model",a.model,
             "--arm",arm,"--name",name,"--port",str(a.port),"--preflight",str(preflight)]
    write(folder/"environment.json",{k:v for k,v in env.items() if k.startswith("ISOCLINE_INFER_")})
    start=time.perf_counter()
    with (folder/"server.log").open("w",encoding="utf-8") as log:
        child=subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT)
        try:
            wait_ready(child,a.port,a.startup_timeout)
            startup=time.perf_counter()-start
            pre=json.loads(preflight.read_text(encoding="utf-8"))
            result=dict(arm=arm,model=a.model,startup_s=startup,preflight=pre,
                        cases=asyncio.run(http_cases(a.port,name,arm,a.repeats,selected,pre["prompt_lengths"],pre["repetitions"])))
            write(folder/"results.json",result)
            return result
        finally:
            stop_child(child)


def preflight_parity(a,b):
    x,y=a["preflight"]["preflight"],b["preflight"]["preflight"]
    return bool(x["passed"] and y["passed"] and x["tokens"]==y["tokens"] and
                a["preflight"]["prompt_lengths"]==b["preflight"]["prompt_lengths"] and
                a["preflight"]["repetitions"]==b["preflight"]["repetitions"])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",default="models/qwen-1.5b")
    p.add_argument("--profile",default="int4_dispatch_sm86_g64.json")
    p.add_argument("--output",default="v2_m8b_summary.json")
    p.add_argument("--output-dir",default="v2_m8b_runs")
    p.add_argument("--repeats",type=int,choices=(1,2,3),default=2)
    p.add_argument("--port",type=int,default=8000)
    p.add_argument("--startup-timeout",type=float,default=300)
    p.add_argument("--skip-512-diagnostic",action="store_true")
    p.add_argument("--reverse-arms",action="store_true",help="Run native arm first (for a repeat on a fresh output directory)")
    p.add_argument("--serve",action="store_true",help=argparse.SUPPRESS)
    p.add_argument("--arm",choices=("reference512","reference2048","native2048"),help=argparse.SUPPRESS)
    p.add_argument("--name",help=argparse.SUPPRESS)
    p.add_argument("--preflight",help=argparse.SUPPRESS)
    a=p.parse_args()
    if a.serve:serve(a);return
    if not (Path(a.model)/"config.json").is_file():p.error("Missing model")
    if not Path(a.profile).is_file():p.error("Missing validated INT4 profile")
    output=Path(a.output_dir).resolve()
    if output.exists():p.error("Choose a new output directory")
    output.mkdir()
    report=dict(schema=1,model=a.model,precision="fp32",graph_limit=2048,cap=CAP,
                repeats=a.repeats,arms={},comparison={},complete=False,
                production_defaults_changed=False)
    try:
        order=("native2048","reference2048") if a.reverse_arms else ("reference2048","native2048")
        for arm in order:
            print(f"Starting {arm}",flush=True)
            report["arms"][arm]=run_arm(a,arm,output/arm,list(CASES))
            write(a.output,report)
            time.sleep(3)
        ref=report["arms"]["reference2048"]
        nat=report["arms"]["native2048"]
        parity=preflight_parity(ref,nat)
        report["preflight_token_parity"]=parity
        for case in CASES:
            width=2048 if "_long_" in case else (1024 if "_mid_" in case else None)
            result=compare_case(ref["cases"][case],nat["cases"][case],parity,required_width=width)
            report["comparison"][case]=result
            emit(stage="comparison",case=case,**result)
        # Retest only the known 512/2048 C4 divergence using exact token IDs.
        # This diagnostic has its own gate and isn't part of the native A/B.
        if not a.skip_512_diagnostic:
            print("Retesting original M7B concurrent long context at 512",flush=True)
            control=run_arm(a,"reference512",output/"reference512",["original_long_c4"])
            report["arms"]["reference512"]=control
            case="original_long_c4"
            diag=compare_case(control["cases"][case],ref["cases"][case],
                              preflight_parity(control,ref),need_native=False,required_width=2048)
            report["context_limit_diagnostic"]=diag
            emit(stage="context_limit_diagnostic",**diag)
        report["all_native_quality_pass"]=parity and all(r["quality_pass"] for r in report["comparison"].values())
        report["all_native_comparable"]=all(r["comparable"] for r in report["comparison"].values())
        # No auto-promotion: this is a benchmark report, not a runtime policy.
        report["complete"]=True
        emit(stage="final",all_native_quality_pass=report["all_native_quality_pass"],
             all_native_comparable=report["all_native_comparable"])
    finally:
        write(a.output,report)
    print("M8B D128 HTTP A/B COMPLETE",flush=True)


if __name__=="__main__":main()
