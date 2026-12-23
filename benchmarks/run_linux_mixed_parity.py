"""Same-history mixed attention audit. No candidate tokens enter the scheduler.

All candidate forwards operate on the same physical prefix and packed input.
The reference overwrites every newly appended KV slot before scheduler commit.
The audit timings are diagnostic only (not warmed, not serving throughput).
"""
from contextlib import contextmanager
from dataclasses import replace
import gc
import math
import os
import time
from unittest.mock import patch

from benchmarks.benchmark_cross_engine import digest
from benchmarks.run_linux_attention_quality import text_windows,logit_metrics
from benchmarks.run_linux_dynamic_block_graph import memory_budget
from benchmarks.run_linux_scaling_preflight import pool_blocks,MIB
from isocline_infer.engine.decode_isolation import FLAG as ISOLATE
from isocline_infer.models.block_table_decode import (
    FLAG,GRAPH_FLAG,RAGGED_FLAG,DYNAMIC_FLAG,DYNAMIC_EAGER_FLAG,MIXED_FLAG)

VARIANTS=("fused8","fused4","gathered","staged32")


def padded_slots(torch,meta):
    """Expand trusted block metadata once; never gather a sentinel slot."""
    n,nb=meta.table.shape
    pos=torch.arange(nb*16,device=meta.table.device,dtype=meta.table.dtype)
    valid=pos[None,:]<meta.lengths[:,None]
    slots=meta.table[:,pos//16]*16+pos[None,:]%16
    return torch.where(valid,slots,slots[:,:1]).reshape(-1),valid


def chunk_ranges(rows,limit=32):
    if rows<1 or limit<1:
        raise ValueError("Invalid row bounds")
    return tuple((i,min(rows,i+limit)) for i in range(0,rows,limit))


def dispatch(torch,name,q,cache,layer,meta,slots_valid,original):
    if name=="fused8":
        return original(q,cache,layer,meta)
    if name=="fused4":
        from isocline_infer.kernels.block_table_gqa import block_table_gqa
        return block_table_gqa(q,cache.keys[layer],cache.values[layer],
                               meta.table,meta.lengths,warps=4)
    if name=="gathered":
        from isocline_infer.models.paged_attention import vectorized_decode_attention
        return vectorized_decode_attention(q,cache,layer,slots_valid)
    if name=="staged32":
        from isocline_infer.kernels.staged_gqa import staged_gqa
        slots,valid=slots_valid
        n,w=valid.shape
        slots=slots.view(n,w)
        k=cache.keys[layer].view(-1,2,64)
        v=cache.values[layer].view(-1,2,64)
        # Existing staged implementation has a strict 32-row range.
        return torch.cat([staged_gqa(q[:,:,a:b,:],k,v,slots[a:b].reshape(-1),
                                     valid[a:b],warps=8)
                          for a,b in chunk_ranges(n)],dim=2)
    raise ValueError("Unknown mixed attention variant")


def compare(torch,ref,candidate,segments,n):
    if ref.shape!=candidate.shape or ref.ndim!=2 or ref.shape[0]!=len(segments) or not 0<n<len(segments):
        raise ValueError("Unexpected mixed logits")
    labels=ref.argmax(-1)
    result={}
    for name,a,b in (("decode",0,n),("prefill",n,len(segments))):
        r=ref[a:b];v=candidate[a:b];y=labels[a:b]
        metric=logit_metrics(torch,r,v,y)
        # Report top-1 margins for genuine same-history disagreements.
        # An exact tie is retained as a zero margin, not a hidden exclusion.
        bad=(v.argmax(-1)!=y).nonzero().flatten().tolist()
        details=[]
        for i in bad:
            scores=r[i].float().topk(2).values
            details.append(dict(request_id=segments[a+i].request_id,
                position=segments[a+i].past_length+segments[a+i].query_length-1,
                reference=int(y[i]),candidate=int(v[i].argmax()),
                reference_margin=float(scores[0]-scores[1])))
        if len(details)!=metric["top1_mismatches"]:
            raise RuntimeError("Mismatch accounting error")
        result[name]=dict(metric,details=details)
    return result


def aggregate(records,variant,kind):
    rows=[r["variants"][variant][kind] for r in records]
    total=sum(r["rows"] for r in rows)
    if not total:
        raise ValueError("Empty audit")
    return dict(rows=total,exact_rows=sum(r["exact_rows"] for r in rows),
        top1_mismatches=sum(r["top1_mismatches"] for r in rows),
        max_abs_error=max(r["max_abs_error"] for r in rows),
        max_relative_rmse=max(r["max_relative_rmse"] for r in rows),
        min_cosine=min(r["min_cosine"] for r in rows),
        # NLL target is the reference greedy token, NOT dataset labels.
        reference_token_nll_delta=sum(r["candidate_nll_sum"]-r["reference_nll_sum"] for r in rows)/total,
        same_history_top1_exact=all(r["top1_mismatches"]==0 for r in rows),
        bitwise_exact=all(r["exact_rows"]==r["rows"] for r in rows))


@contextmanager
def audit_forward(torch,model,records,persist):
    from isocline_infer.models import attention
    forward=model.forward_batch
    original=attention.decode_attention

    def timed(batch,cache,**kwargs):
        torch.cuda.synchronize()
        start=time.perf_counter()
        result=forward(batch,cache,**kwargs)
        torch.cuda.synchronize()
        return result,(time.perf_counter()-start)*1000

    def wrapped(batch,cache,decode_metadata=None):
        meta=getattr(batch,"mixed_block_decode_metadata",None)
        if meta is None:
            return forward(batch,cache,decode_metadata=decode_metadata)
        if decode_metadata is not None:
            raise RuntimeError("Mixed audit received pure decode metadata")
        n=meta.table.shape[0]
        plain=replace(batch,mixed_block_decode_metadata=None)
        ref,elapsed=timed(plain,cache)
        record=dict(step=len(records),decode_rows=n,prefill_rows=len(batch.segments)-n,
                    packed_tokens=batch.num_tokens,reference_ms=elapsed,variants={})
        # Alternate candidate order to reduce fixed-order effects. These
        # are first-use-inclusive diagnostic times, never a speed gate.
        order=VARIANTS if len(records)%2==0 else tuple(reversed(VARIANTS))
        try:
            for name in order:
                slots_valid=padded_slots(torch,meta) if name in ("gathered","staged32") else None
                calls=0
                def route(q,cache,layer,metadata):
                    nonlocal calls
                    if metadata is not meta:
                        raise RuntimeError("Unexpected mixed metadata identity")
                    calls+=1
                    return dispatch(torch,name,q,cache,layer,metadata,slots_valid,original)
                with patch.object(attention,"decode_attention",route):
                    got,ms=timed(batch,cache)
                if calls!=model.config.num_hidden_layers or not math.isfinite(ms) or ms<=0:
                    raise RuntimeError("Incomplete candidate forward")
                record["variants"][name]=dict(compare(torch,ref,got,batch.segments,n),forward_ms=ms)
                del got
        finally:
            # Candidate writes touch exactly the same append slots. The
            # reference sees its own new per-layer writes; history is
            # immutable. Restore canonical KV even after a failed metric.
            restored,_=timed(plain,cache)
        if not bool(torch.equal(ref,restored)):
            raise RuntimeError("Reference replay changed after candidate writes")
        records.append(record)
        if len(records)%10==0:
            print("MIXED_PARITY_PROGRESS",len(records),flush=True)
            persist()
        return restored

    with patch.object(model,"forward_batch",wrapped):
        yield


def run_case(torch,model,tok,b,c,report,persist):
    from benchmarks.run_linux_dynamic_scheduler import wave,workload
    from benchmarks.run_linux_g32_mlp_model import release
    from isocline_infer.engine.batch_executor import BatchedModelExecutor
    work=workload(text_windows(tok,c+16,12),b,c)
    os.environ.update({FLAG:"1",GRAPH_FLAG:"1",RAGGED_FLAG:"1",DYNAMIC_FLAG:"1",
                       DYNAMIC_EAGER_FLAG:"1",ISOLATE:"0",MIXED_FLAG:"1"})
    torch.cuda.empty_cache()
    free,_=torch.cuda.mem_get_info()
    mem=memory_budget(b,c,free,True)
    mem["headroom_mib"]+=512
    mem["admitted"]=mem["estimated_pool_peak_mib"]+mem["headroom_mib"]<=mem["free_before_mib"]
    records=[]
    report.update(batch=b,context=c,workload_sha256=digest(work),memory_budget=mem,records=records)
    persist()
    if not mem["admitted"]:
        report["status"]="skipped_memory_budget";persist();return
    ex=None
    try:
        torch.cuda.reset_peak_memory_stats()
        ex=BatchedModelExecutor(model,num_blocks=pool_blocks(b,c),block_size=16)
        if not ex.mixed_block_decode or not ex.decode_graphs.dynamic_block_graph:
            raise RuntimeError("Mixed audit path unavailable")
        with audit_forward(torch,model,records,persist):
            canonical=wave(torch,ex,b,c,work,False)
        if (not records or len(records)!=canonical["mixed_block_steps"]
                or sum(r["decode_rows"] for r in records)!=canonical["mixed_block_rows"]):
            raise RuntimeError("Audit coverage disagrees with scheduler")
        summary={name:{kind:aggregate(records,name,kind) for kind in ("decode","prefill")}
                 for name in VARIANTS}
        report.update(status="ok",summary=summary,canonical_output_sha256=canonical["output_sha256"],
            canonical_completed=canonical["completed"],canonical_output_tokens=canonical["output_tokens"],
            audit_steps=len(records),peak_allocated_mib=torch.cuda.max_memory_allocated()/MIB,
            peak_reserved_mib=torch.cuda.max_memory_reserved()/MIB,
            qualification="same-history diagnostic only; no serving or speed qualification")
        print("MIXED_PARITY_CASE",b,c,summary,flush=True)
    finally:
        if ex is not None:
            release(ex,list(ex.cache.requests.values()))
            del ex
        gc.collect();torch.cuda.empty_cache()
        persist()
