"""Locate 1.5B nonfinite logits and test an opt-in FP32 attention remedy."""
import argparse
import gc
import json
import os
from pathlib import Path
import time
from unittest.mock import patch

import torch


def emit(**r):print(json.dumps(r,allow_nan=False),flush=True)


def tstats(t):
    a=t.detach().float()
    finite=torch.isfinite(a)
    n=int(finite.sum().item())
    return dict(shape=list(t.shape),dtype=str(t.dtype),nonfinite=a.numel()-n,
                max_finite_abs=float(a[finite].abs().max().item()) if n else None)


def trace_direct(model,ids,mode,reference=False):
    """Hook only normal eager forward. No hooks or device checks in graphs."""
    import isocline_infer.models.attention as attention
    from isocline_infer.models.int4_native_model import NativeInt4Linear
    from isocline_infer.models.int4_quantization import Int4Linear
    from contextlib import nullcontext
    os.environ["ISOCLINE_INFER_ATTENTION_PRECISION"]=mode
    first=[];attn_failure=[];handles=[]
    def hook(name):
        def check(mod,inputs,out):
            if first:return
            if not torch.is_tensor(out):return
            if bool(torch.isfinite(out).all()):return
            first.append(dict(module=name,type=type(mod).__name__,
                output=tstats(out),inputs=[tstats(x) for x in inputs if torch.is_tensor(x)]))
        return check
    for name,mod in model.named_modules():
        if name:handles.append(mod.register_forward_hook(hook(name)))
    original=attention.scaled_dot_product_attention
    def probe(q,k,v,causal=True):
        out=original(q,k,v,causal=causal)
        if not attn_failure and not bool(torch.isfinite(out).all()):
            raw=torch.matmul(q.float(),k.float().transpose(-2,-1))
            attn_failure.append(dict(q=tstats(q),k=tstats(k),v=tstats(v),output=tstats(out),
                raw_qk=tstats(raw),scaled_qk=tstats(raw/q.shape[-1]**.5),
                raw_scores_over_fp16_range=int((raw.abs()>65504).sum().item())))
        return out
    try:
        ctx=patch.object(NativeInt4Linear,"forward",Int4Linear.forward) if reference else nullcontext()
        with patch.object(attention,"scaled_dot_product_attention",probe),ctx:
            logits=model(ids,last_token_only=True).float()
        stats=dict(mode=mode,reference=reference,logits=tstats(logits),
                   first_nonfinite_module=first[0] if first else None,
                   first_nonfinite_attention=attn_failure[0] if attn_failure else None)
        emit(stage="direct_trace",**stats)
        return logits,stats
    finally:
        for h in handles:h.remove()


def compare(a,b):
    finite_ref=bool(torch.isfinite(a).all());finite_native=bool(torch.isfinite(b).all())
    if not finite_ref or not finite_native:
        return dict(finite_ref=finite_ref,finite_native=finite_native,
                    relative_rmse=None,top1_equal=None,top5_overlap=None,passed=False)
    rmse=float((a-b).norm()/a.norm().clamp_min(1e-8))
    greedy=bool(torch.equal(a.argmax(-1),b.argmax(-1)))
    overlap=float((a.topk(5,-1).indices.unsqueeze(-1)==b.topk(5,-1).indices.unsqueeze(-2)).any(-1).float().mean())
    return dict(finite_ref=True,finite_native=True,relative_rmse=rmse,top1_equal=greedy,
                top5_overlap=overlap,passed=rmse<=.02 and greedy and overlap>=.8)


def packed_run(ex,prompts,tok,max_new=8):
    from isocline_infer.engine.batch import BatchItem
    states=[ex.create_request(f"r{i}") for i in range(len(prompts))]
    generated=[[] for _ in prompts]
    started=time.perf_counter()
    try:
        pending={}
        for start in range(0,max(map(len,prompts)),128):
            indices=[i for i,p in enumerate(prompts) if start<len(p)]
            items=[BatchItem(states[i],prompts[i][start:start+128]) for i in indices]
            logits=ex.execute_batch(items,greedy=False)
            if not torch.isfinite(logits).all():
                return dict(passed=False,failed_stage="prefill",offset=start,logits=tstats(logits))
            rows=logits.argmax(-1).tolist()
            for i,t in zip(indices,rows):
                if start+128>=len(prompts[i]):pending[i]=int(t)
        for i in pending:generated[i].append(pending[i])
        active=[i for i in pending if pending[i] not in tok.stop_token_ids]
        while active:
            logits=ex.execute_batch([BatchItem(states[i],[generated[i][-1]]) for i in active],greedy=False)
            if not torch.isfinite(logits).all():
                return dict(passed=False,failed_stage="decode",step=max(map(len,generated)),logits=tstats(logits))
            rows=logits.argmax(-1).tolist()
            for i,t in zip(active,rows):generated[i].append(int(t))
            active=[i for i in active if len(generated[i])<max_new and generated[i][-1] not in tok.stop_token_ids]
        # Explicitly reject the observed repeating-zero degeneration.
        collapsed=any(len(o)>=4 and len(set(o))==1 for o in generated)
        return dict(passed=not collapsed,degenerate_repetition=collapsed,tokens=generated,
                    texts=[tok.decode(o) for o in generated],elapsed_s=time.perf_counter()-started,
                    peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20)
    finally:
        for s in states:ex.release_request(s)
        ex.clear_prefix_cache();ex.cache.allocator.check_invariants()
        assert ex.cache.allocator.num_free==ex.cache.num_blocks


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",default="models/qwen-1.5b")
    p.add_argument("--output",default="v2_m7a1_summary.json")
    a=p.parse_args()
    os.environ.update(ISOCLINE_INFER_INT4_BACKEND="adaptive",ISOCLINE_INFER_INT4_GROUP_SIZE="64",
                      ISOCLINE_INFER_INT4_LOAD_ROWS="512",ISOCLINE_INFER_KV_CACHE_DTYPE="fp16",
                      ISOCLINE_INFER_PREFILL_ATTENTION="reference",ISOCLINE_INFER_BATCHED_GRAPH="0",
                      ISOCLINE_INFER_PADDED_GRAPH="1",ISOCLINE_INFER_GRAPH_GREEDY="1",
                      ISOCLINE_INFER_REUSE_GRAPH_METADATA="1",ISOCLINE_INFER_MAX_DECODE_GRAPHS="6",
                      ISOCLINE_INFER_VECTORIZED_DECODE="1",ISOCLINE_INFER_NATIVE_PAGED_ATTENTION="0",
                      ISOCLINE_INFER_NATIVE_RMSNORM="0",ISOCLINE_INFER_FUSED_RESIDUAL_RMSNORM="0",
                      ISOCLINE_INFER_FUSED_SWIGLU="0",ISOCLINE_INFER_ATTENTION_PRECISION="legacy")
    if not torch.cuda.is_available():raise RuntimeError("CUDA required")
    torch.backends.cuda.matmul.allow_tf32=False
    from isocline_infer.models.weight_loader import load_model
    from isocline_infer.models.tokenizer import Tokenizer
    from isocline_infer.engine.batch_executor import BatchedModelExecutor
    model=load_model(a.model,weight_quantization="int4_stream")
    tok=Tokenizer(a.model)
    prompts=["What is the capital of Karnataka?","Explain continuous batching in one sentence."]
    traces=[];comparisons=[]
    for prompt in prompts:
        ids=torch.tensor([tok.encode_chat([{"role":"user","content":prompt}])],device="cuda")
        for mode in ("legacy","fp32"):
            r,rs=trace_direct(model,ids,mode,reference=True)
            n,ns=trace_direct(model,ids,mode,reference=False)
            result=compare(r,n)
            traces.append(dict(prompt=prompt,mode=mode,reference=rs,native=ns))
            row=dict(prompt=prompt,mode=mode,**result)
            emit(stage="quality_comparison",**row);comparisons.append(row)
    direct_pass=all(r["passed"] for r in comparisons if r["mode"]=="fp32")
    results=[]
    if direct_pass:
        os.environ["ISOCLINE_INFER_ATTENTION_PRECISION"]="fp32"
        short=[list(tok.encode_chat([{"role":"user","content":s}])) for s in [
            "Explain why the sky appears blue in two sentences.",
            "Write a Python function that returns a factorial.",
            "What is the difference between RAM and storage?",
            "Describe benefits of unit testing."]]
        text=("Paged attention manages physically noncontiguous KV cache blocks. "
              "Continuous batching schedules tokens from independent requests. ")*100
        long=list(tok.encode_chat([{"role":"user","content":text}]))[:1024]
        assert len(long)==1024
        cases={"short_b1":short[:1],"short_b4":short,"long_b1":[long]}
        eager={}
        for graph in (False,True):
            os.environ["ISOCLINE_INFER_BATCHED_GRAPH"]="1" if graph else "0"
            ex=BatchedModelExecutor(model,num_blocks=128,block_size=16)
            for name,ps in cases.items():
                c0=ex.decode_graphs.captures if graph else 0
                r0=ex.decode_graphs.replays if graph else 0
                torch.cuda.reset_peak_memory_stats()
                row=packed_run(ex,ps,tok)
                if graph:
                    # Replay same workload, verify logits on both capture and replay.
                    first=row
                    row=packed_run(ex,ps,tok)
                    row["capture_run_pass"]=first["passed"]
                    row["capture_replay_parity"]=first.get("tokens")==row.get("tokens")
                    row["eager_graph_parity"]=eager[name].get("tokens")==row.get("tokens")
                    row["passed"]=row["passed"] and first["passed"] and row["capture_replay_parity"] and row["eager_graph_parity"]
                    row["graph_captures"]=ex.decode_graphs.captures-c0
                    row["graph_replays"]=ex.decode_graphs.replays-r0
                    if name!="long_b1":row["passed"]=row["passed"] and row["graph_replays"]>0
                else:eager[name]=row
                entry=dict(mode="graph" if graph else "eager",workload=name,**row)
                emit(stage="packed_generation",**entry);results.append(entry)
            del ex;gc.collect();torch.cuda.empty_cache()
    report=dict(schema=1,gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
                model=a.model,traces=traces,comparisons=comparisons,packed=results,
                fp32_direct_pass=direct_pass,
                fp32_packed_pass=bool(results) and all(r["passed"] for r in results))
    report["repair_pass"]=report["fp32_direct_pass"] and report["fp32_packed_pass"]
    Path(a.output).write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    emit(stage="final",repair_pass=report["repair_pass"],fp32_direct_pass=direct_pass,
         fp32_packed_pass=report["fp32_packed_pass"])
    print("M7A1 ATTENTION PRECISION DIAGNOSTIC COMPLETE",flush=True)


if __name__=="__main__":main()
