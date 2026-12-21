"""Same-physical-history attention comparison on genuine model-generated KV.

Four independent deterministic text prefixes are physically copied to distinct
request blocks. At each teacher-forced step the original eager model executes
first, alternatives overwrite only the reserved append slot, then the original
eager forward restores that slot before commit. Inspect attention/decoder
activation divergence on the first step. Compare graph separately to matched
padded eager. Repeat with W8A8 and with its activation quantization bypassed,
using the same original FP16 parameters. This is a small diagnostic quality
fixture, not a perplexity dataset, HTTP throughput test or release gate.
"""
import argparse
from contextlib import contextmanager,nullcontext,ExitStack
import gc
import json
import math
import os
from pathlib import Path
import subprocess
from unittest.mock import patch

from benchmarks.benchmark_cross_engine import save,digest
from benchmarks.run_linux_fp16_comparison import ROOT,configure_linux_threading

CASES=((64,256),(128,256),(256,256),(128,512),(256,512),(128,1024))
TOPICS=(
    ("A railway timetable", "The dispatcher records the arrival and departure of each train, checks platform capacity, and keeps a second record for unexpected delays."),
    ("A community garden", "The gardeners measure soil moisture, record the seasonal harvest, and rotate the planting beds before the next group arrives."),
    ("A coastal weather station", "A technician compares wind direction, humidity and pressure with the previous observation and explains why a single reading cannot establish a long-term trend."),
    ("A reading room", "The librarian organizes books by subject, tracks loans, and prepares a quiet workspace for visitors who need to compare several reference volumes."),
    ("A water supply system", "The engineer measures pressure at different points, reviews the flow meter history, and investigates unusual changes before proposing a repair."),
    ("A ceramics workshop", "The instructor demonstrates how clay is shaped, records drying times, and invites students to compare the surface finish of their completed pieces."),
    ("A city bus depot", "The supervisor checks the maintenance schedule, arranges spare vehicles, and updates route information for passengers whenever a service changes."),
    ("A software test laboratory", "The team tests a small change against known examples, preserves original input data, and investigates unexpected results before approving a new release."),
    ("An archive of maps", "The cataloguer compares scale and orientation, stores notes about revisions, and uses a separate index to locate each historical document."),
    ("A mountain trail", "The guide reviews the route, checks the condition of the path, and leaves written observations for the next group of walkers."),
    ("A small observatory", "The researcher records each instrument setting and repeats the observation when a cloud obscures the target, retaining both the raw measurements and a cleaned summary."),
    ("A bakery production log", "The baker compares ingredient batches, checks the temperature of the oven, and documents each change in preparation so that the method can be repeated.")
)


def parse_cases(values):
    result=tuple(tuple(map(int,x.split(":"))) for x in values)
    if not result or len(set(result))!=len(result) or any(x not in CASES for x in result):
        raise ValueError("Invalid or repeated diagnostic case")
    return result


def text_windows(tokenizer,total,sources=4):
    rows=[]
    for offset in range(sources):
        # Different order and section context for each deterministic prefix.
        sections=[]
        for i in range(48):
            name,body=TOPICS[(offset+i)%len(TOPICS)]
            sections.append(f"Entry {i+1}. {name}. {body} The record identifies what was observed, "
                            f"which comparison was made, and what remains uncertain. "
                            f"The next entry follows the same method with a different subject.")
        ids=tokenizer.encode("\n\n".join(sections),add_special_tokens=False)
        if len(ids)<total:
            raise ValueError("Text fixture too short")
        rows.append(list(ids[:total]))
    if len({tuple(r) for r in rows})!=sources:
        raise ValueError("Duplicate text prefixes")
    return rows


def logit_metrics(torch,ref,out,labels):
    import torch.nn.functional as F
    if out.shape!=ref.shape or ref.ndim!=2 or labels.shape!=(ref.shape[0],):
        raise ValueError("Logit shape mismatch")
    if not bool(torch.isfinite(ref).all() and torch.isfinite(out).all()):
        raise RuntimeError("Nonfinite diagnostic logits")
    q=dict(rows=ref.shape[0],exact_rows=0,top1_mismatches=0,max_abs_error=0.,
           max_relative_rmse=0.,min_cosine=1.,reference_nll_sum=0.,candidate_nll_sum=0.)
    for i in range(0,ref.shape[0],8):
        a,b=ref[i:i+8].float(),out[i:i+8].float()
        d=(a-b)
        q["exact_rows"]+=int((a==b).all(-1).sum().item())
        q["top1_mismatches"]+=int((a.argmax(-1)!=b.argmax(-1)).sum().item())
        q["max_abs_error"]=max(q["max_abs_error"],float(d.abs().max()))
        q["max_relative_rmse"]=max(q["max_relative_rmse"],float((d.square().mean(-1).sqrt()/
                                     a.square().mean(-1).sqrt().clamp_min(1e-8)).max()))
        q["min_cosine"]=min(q["min_cosine"],float(F.cosine_similarity(a,b,dim=-1).min()))
        y=labels[i:i+8]
        q["reference_nll_sum"]+=float(F.cross_entropy(a,y,reduction="sum"))
        q["candidate_nll_sum"]+=float(F.cross_entropy(b,y,reduction="sum"))
    return q


def summarize(rows):
    n=sum(x["rows"] for x in rows)
    if n<=0:
        raise ValueError("Empty comparison")
    result=dict(rows=n,exact_rows=sum(x["exact_rows"] for x in rows),
                top1_mismatches=sum(x["top1_mismatches"] for x in rows),
                max_abs_error=max(x["max_abs_error"] for x in rows),
                max_relative_rmse=max(x["max_relative_rmse"] for x in rows),
                min_cosine=min(x["min_cosine"] for x in rows),
                reference_nll=sum(x["reference_nll_sum"] for x in rows)/n,
                candidate_nll=sum(x["candidate_nll_sum"] for x in rows)/n)
    result["nll_delta"]=result["candidate_nll"]-result["reference_nll"]
    result["bitwise_exact"]=result["exact_rows"]==n
    result["diagnostic_gate"]=(result["top1_mismatches"]==0 and
            result["max_relative_rmse"]<=.01 and result["min_cosine"]>=.9999 and
            abs(result["nll_delta"])<=.01)
    return result


@contextmanager
def activation_trace(model,enabled):
    values={}
    if not enabled:
        yield values
        return
    def wrapper(fn,name):
        def wrapped(*args,**kwargs):
            out=fn(*args,**kwargs)
            values[name]=out.detach().cpu()
            return out
        return wrapped
    with ExitStack() as stack:
        for i,layer in enumerate(model.model.layers):
            for name,obj in (("attention",layer.self_attn),("decoder",layer)):
                stack.enter_context(patch.object(obj,"forward_batch",
                    wrapper(obj.forward_batch,f"{i}:{name}")))
        yield values


def layer_metrics(torch,ref,cand):
    result=[]
    if ref.keys()!=cand.keys():
        raise ValueError("Layer trace mismatch")
    for key,a in ref.items():
        b=cand[key]
        x,y=a.float(),b.float()
        err=x-y
        result.append(dict(stage=key,exact=bool(torch.equal(a,b)),
                           max_abs_error=float(err.abs().max()),
                           relative_rmse=float(err.square().mean().sqrt()/x.square().mean().sqrt().clamp_min(1e-8))))
    return result


def seed_histories(torch,ex,rows,n,history):
    from isocline_infer.engine.batch import BatchItem
    states=[]
    ex.cache.keys.zero_()
    ex.cache.values.zero_()
    for i,tokens in enumerate(rows):
        state=ex.create_request(f"source-{i}")
        states.append(state)
        for start in range(0,history,128):
            ex.execute_batch([BatchItem(state,tokens[start:min(start+128,history)])])
        if state.length!=history:
            raise RuntimeError("Incorrect real prefix length")
    for i in range(len(rows),n):
        source=states[i%len(rows)]
        state=ex.create_request(f"copy-{i}")
        states.append(state)
        ex.cache.reserve(state,history)
        src=torch.tensor(source.block_table,device=ex.device,dtype=torch.long)
        dst=torch.tensor(state.block_table,device=ex.device,dtype=torch.long)
        for x in (ex.cache.keys,ex.cache.values):
            x.index_copy_(1,dst,x.index_select(1,src))
        ex.cache.commit(state,history)
    if len({block for s in states for block in s.block_table})!=sum(s.num_blocks for s in states):
        raise RuntimeError("Physical KV blocks unexpectedly shared")
    return states


def run_case(torch,model,rows,b,c,steps,mode,warps,report,persist):
    from isocline_infer.engine.batch import BatchItem
    from isocline_infer.engine.batch_executor import BatchedModelExecutor
    from isocline_infer.engine.batched_graph import BatchedDecodeGraphs,prepare_slots
    from isocline_infer.models.paged_attention import prepare_decode_batch
    from isocline_infer.models.chunked_decode import DecodeChunks
    from isocline_infer.models import attention,w8a8_model
    from isocline_infer.kernels.block_table_gqa import block_table_gqa
    from benchmarks.run_linux_scaling_preflight import pool_blocks
    from benchmarks.run_linux_g32_mlp_model import release
    from benchmarks.run_linux_scaling_preflight import budget
    history=c-steps
    graph_case=b*c<=65536 and c<=512
    free,_=torch.cuda.mem_get_info()
    report["memory_budget"]=budget(b,c,free,graph=graph_case)
    if not report["memory_budget"]["admitted"]:
        report["status"]="skipped_memory_budget"
        return
    ex=None;graph=None;states=[]
    w8a8_model.reset_stats()
    try:
        ex=BatchedModelExecutor(model,num_blocks=pool_blocks(b,c),block_size=16)
        # For an exception during seeding, release all registered live states.
        states=seed_histories(torch,ex,rows,b,history)
        if graph_case:
            with patch.dict("os.environ",{"ISOCLINE_INFER_HIGH_CONCURRENCY_GRAPH":"1"}):
                graph=BatchedDecodeGraphs(model,ex.cache,ex.device)
        candidates=["padded_eager","graph_vs_padded","graph_vs_original"] if graph_case else ["chunked","aligned_chunked"]
        if c<=512:
            candidates.append("direct_block")
        report["steps"]=[]
        report["layer_trace"]={}
        for step in range(steps):
            logical=history+step
            ids=[rows[i%len(rows)][logical] for i in range(b)]
            labels=torch.tensor([rows[i%len(rows)][logical+1] for i in range(b)],device="cuda",dtype=torch.long)
            for state in states:
                ex.cache.reserve(state,1)
            batch=ex.build_batch([BatchItem(s,[t],is_decode=True) for s,t in zip(states,ids)])
            with activation_trace(model,step==0) as ref_trace:
                reference=model.forward_batch(batch,ex.cache)
            result=dict(step=step,context=logical+1,comparisons={})
            def compare(name,output,base=reference,trace=None):
                result["comparisons"][name]=logit_metrics(torch,base,output,labels)
                if trace is not None and step==0:
                    report["layer_trace"][name]=layer_metrics(torch,ref_trace,trace)
            if graph_case:
                # Use exactly the static graph width and mask in eager control.
                padded_meta=prepare_slots(batch,c)
                with activation_trace(model,step==0) as trace:
                    padded=model.forward_batch(batch,ex.cache,decode_metadata=padded_meta)
                compare("padded_eager",padded,trace=trace)
                graph_logits=graph.try_forward(batch,greedy=False)
                if graph_logits is None:
                    raise RuntimeError("High graph did not activate")
                compare("graph_vs_padded",graph_logits,base=padded)
                compare("graph_vs_original",graph_logits)
                del padded,graph_logits
            else:
                for name,align in (("chunked",1),("aligned_chunked",16)):
                    meta=prepare_decode_batch(batch,chunked=True,chunk_alignment=align)
                    if not isinstance(meta,DecodeChunks):
                        raise RuntimeError("Expected bounded chunk metadata")
                    with activation_trace(model,step==0) as trace:
                        out=model.forward_batch(batch,ex.cache,decode_metadata=meta)
                    compare(name,out,trace=trace)
                    del out
            if c<=512:
                # Direct block-table path is isolated to this call. The model
                # still performs its ordinary Q/K/V projection and cache write.
                table=torch.tensor([s.block_table for s in states],device="cuda",dtype=torch.long)
                lengths=torch.full((b,),logical+1,device="cuda",dtype=torch.long)
                marker=object()
                def direct(q,cache,layer_idx,metadata):
                    if metadata is not marker:
                        raise RuntimeError("Unexpected direct metadata")
                    return block_table_gqa(q,cache.keys[layer_idx],cache.values[layer_idx],table,lengths,warps=warps)
                with patch.object(attention,"decode_attention",direct),activation_trace(model,step==0) as trace:
                    out=model.forward_batch(batch,ex.cache,decode_metadata=marker)
                compare("direct_block",out,trace=trace)
                del out
            # Restore the actual append slot from the original computation.
            restored=model.forward_batch(batch,ex.cache)
            if not torch.equal(reference,restored):
                raise RuntimeError("Reference replay changed on identical physical history")
            del restored,reference
            for state in states:
                ex.cache.commit(state,1)
            report["steps"].append(result)
            print("QUALITY",mode,b,c,step,json.dumps(result["comparisons"]),flush=True)
            persist()
        report["summary"]={k:summarize([x["comparisons"][k] for x in report["steps"]]) for k in candidates}
        report["graph"]=None if graph is None else graph.stats()
        report["w8a8_calls"]=w8a8_model.stats()
        if bool(report["w8a8_calls"])!=(mode=="w8a8"):
            raise RuntimeError("Unexpected projection mode activation")
        if graph is not None and graph.replays!=steps:
            raise RuntimeError("Unexpected graph replay count")
        report["status"]="ok"
    finally:
        del graph
        if ex is not None:
            release(ex,list(ex.cache.requests.values()))
            del ex
        gc.collect()
        torch.cuda.empty_cache()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-path",type=Path,required=True)
    p.add_argument("--output-dir",type=Path,required=True)
    p.add_argument("--cases",nargs="+",default=["64:256","128:1024","256:512"])
    p.add_argument("--steps",type=int,default=4)
    p.add_argument("--direct-warps",type=int,choices=(4,8),default=8)
    a=p.parse_args()
    cases=parse_cases(a.cases)
    if a.output_dir.exists() or not 2<=a.steps<=8:
        p.error("Fresh output and steps 2..8 required")
    configure_linux_threading()
    from run_isocline_infer_v2 import plan,clean_environment
    from benchmarks.run_linux_tuned_w8a8 import overrides
    from benchmarks.profile_linux_smooth_w8a8 import load_profile_model
    from benchmarks.run_linux_fused_w8a8_ablation import runtime_probe
    settings=plan("small-fp16",model_path=a.model_path)["environment"]
    settings.update(overrides("tuned"))
    settings.update(ISOCLINE_INFER_BATCHED_GRAPH="0",ISOCLINE_INFER_PADDED_GRAPH="0",
                    ISOCLINE_INFER_HIGH_CONCURRENCY_GRAPH="0",ISOCLINE_INFER_FUSED_GRAPH_METADATA="0",
                    ISOCLINE_INFER_REUSE_GRAPH_METADATA="1",ISOCLINE_INFER_PACKED_BATCH_METADATA="1",
                    ISOCLINE_INFER_COMPACT_DECODE_METADATA="1",ISOCLINE_INFER_VECTORIZED_DECODE="1",
                    ISOCLINE_INFER_CHUNKED_DECODE="0",ISOCLINE_INFER_COLD_PREFILL_GRAPH="0",
                    ISOCLINE_INFER_W8A8_GRAPH_PLAN="",ISOCLINE_INFER_PROFILE="0")
    env=clean_environment(os.environ,settings)
    os.environ.clear();os.environ.update(env)
    import torch
    from transformers import AutoTokenizer
    from isocline_infer.models.weight_loader import load_model
    from isocline_infer.models import w8a8_model
    from isocline_infer.kernels.preload import preload_cuda_extensions
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0)!=(8,6):
        raise RuntimeError("SM86 CUDA required")
    a.output_dir.mkdir(parents=True)
    q=dict(complete=False,scope=__doc__,runtime=runtime_probe(),steps=a.steps,
           commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
           independent_prefixes=4,direct_warps=a.direct_warps,cases=[])
    def persist():save(a.output_dir/"quality.json",q)
    persist()
    model=load_profile_model(torch,load_model,a.model_path)
    preload_cuda_extensions()
    cfg=model.config
    if (cfg.hidden_size,cfg.num_attention_heads,cfg.num_key_value_heads,cfg.head_dim,
            cfg.num_hidden_layers,cfg.vocab_size)!=(896,14,2,64,24,151936):
        raise ValueError("Expected Qwen2.5-0.5B geometry")
    tok=AutoTokenizer.from_pretrained(str(a.model_path),local_files_only=True)
    try:
        with torch.inference_mode():
            for mode in ("fp16","w8a8"):
                # The original FP16 parameters remain resident in this model.
                # Skip dynamic activation quantization for the FP16 control.
                guard=patch.object(w8a8_model,"eligible",lambda *_:False) if mode=="fp16" else nullcontext()
                with guard:
                    for b,c in cases:
                        rows=text_windows(tok,c+1)
                        report=dict(batch=b,context=c,mode=mode,history=c-a.steps,prompt_sha256=digest(rows),status="started")
                        q["cases"].append(report);persist()
                        try:
                            run_case(torch,model,rows,b,c,a.steps,mode,a.direct_warps,report,persist)
                        except Exception as exc:
                            report["status"]="error";report["error"]=repr(exc)
                            persist();raise
                        persist()
            q["complete"]=True
    finally:
        persist()


if __name__=="__main__":
    main()
