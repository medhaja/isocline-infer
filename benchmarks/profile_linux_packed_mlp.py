"""Real direct-GQA decode, representative layer FP16 packed gate/up profiling.

Isolates the projection/activation and complete MLP paths on captured
hidden states. Timings are independent device graphs, not executor TPS.
"""
import gc
import os
import json

from benchmarks.run_gpu_roofline import event_timings,gpu_snapshot
from benchmarks.run_linux_scaling_preflight import pool_blocks,budget
from benchmarks.run_linux_attention_quality import seed_histories

LAYERS=(0,12,23)


def errors(torch,ref,candidate):
    if ref.shape!=candidate.shape or not bool(torch.isfinite(ref).all() and torch.isfinite(candidate).all()):
        raise RuntimeError("Invalid packed MLP output")
    diff=ref.float()-candidate.float()
    return dict(bitwise_exact=bool(torch.equal(ref.view(torch.int16),candidate.view(torch.int16))),
                max_abs_error=float(diff.abs().max()),
                relative_rmse=float(diff.square().mean().sqrt()/ref.float().square().mean().sqrt().clamp_min(1e-8)))


def capture_panel(torch,model,rows,b,c,*,offset=8):
    from isocline_infer.engine.batch import BatchItem
    from isocline_infer.engine.batch_executor import BatchedModelExecutor
    from isocline_infer.models.block_table_decode import FLAG,GRAPH_FLAG
    from isocline_infer.models.packed_mlp import configure_packed_gate_up
    from benchmarks.run_linux_g32_mlp_model import release
    for env,val in ((FLAG,"1"),(GRAPH_FLAG,"0"),("ISOCLINE_INFER_BATCHED_GRAPH","0"),
                    ("ISOCLINE_INFER_HIGH_CONCURRENCY_GRAPH","0")):
        os.environ[env]=val
    configure_packed_gate_up(model,False)
    free,_=torch.cuda.mem_get_info()
    if not budget(b,c,free,graph=False)["admitted"]:
        raise RuntimeError("Insufficient memory for packed MLP activation capture")
    ex=None;hooks=[];panels={}
    try:
        ex=BatchedModelExecutor(model,num_blocks=pool_blocks(b,c),block_size=16)
        if not ex.block_table_decode or ex.decode_graphs is not None:
            raise RuntimeError("Expected direct eager activation capture")
        history=c-offset
        states=seed_histories(torch,ex,rows,b,history)
        def hook(index,args):
            if index in panels:
                raise RuntimeError("Duplicate layer snapshot")
            x=args[0]
            if x.shape!=(1,b,896):
                raise RuntimeError(f"Unexpected MLP input {tuple(x.shape)}")
            panels[index]=x.detach().contiguous().clone()
        for i in LAYERS:
            mod=model.model.layers[i].mlp
            hooks.append(mod.register_forward_pre_hook(lambda _,args,j=i:hook(j,args)))
        ex.execute_batch([BatchItem(s,[rows[i%len(rows)][history]],is_decode=True)
                          for i,s in enumerate(states)],greedy=True)
        if set(panels)!=set(LAYERS):
            raise RuntimeError("Incomplete activation capture")
        return panels
    finally:
        for hook in hooks:hook.remove()
        if ex is not None:
            release(ex,list(ex.cache.requests.values()))
            del ex
        gc.collect();torch.cuda.empty_cache()


def profile(torch,model,rows,b,c,repeats=6):
    from isocline_infer.models.swiglu_activation import swiglu_activation
    from isocline_infer.models.packed_mlp import configure_packed_gate_up
    panels=capture_panel(torch,model,rows,b,c)
    report=dict(gpu_before=gpu_snapshot(),layers=[])
    try:
        for i in LAYERS:
            mlp=model.model.layers[i].mlp
            x=panels[i]
            if mlp._packed_gate_up_weight is None:
                raise RuntimeError("Packed weights not prepared")
            def reference():
                return swiglu_activation(mlp.gate_proj(x),mlp.up_proj(x))
            def baseline_full():
                return mlp.down_proj(reference())
            mlp._packed_gate_up_enabled=True
            if not mlp._use_packed_gate_up(x):
                raise RuntimeError("Packed real MLP input ineligible")
            def packed():
                return mlp.packed_gate_activation(x)
            def packed_full():
                return mlp.down_proj(packed())
            ref=reference()
            r=dict(layer=i,activation=errors(torch,ref,packed()),
                   full_mlp=errors(torch,baseline_full(),packed_full()))
            for name,old,new in (("gate_activation",reference,packed),
                                 ("full_mlp",baseline_full,packed_full)):
                before=event_timings(torch,old,repeats,graph=True,label="mlp_ref_"+name)
                candidate=event_timings(torch,new,repeats,graph=True,label="mlp_packed_"+name)
                after=event_timings(torch,old,repeats,graph=True,label="mlp_ref_after_"+name)
                a,btime,ct=(v["median_ms"] for v in (before,after,candidate))
                r[name+"_timing"]=dict(reference_before=before,reference_after=after,
                                       candidate=candidate,stable=max(a,btime)/min(a,btime)<=1.15,
                                       bracketed_speedup=min(a,btime)/ct)
            r["down_only"]=event_timings(torch,lambda:mlp.down_proj(ref),repeats,graph=True,label="mlp_down")
            report["layers"].append(r)
            print("PACKED_MLP_LAYER",b,c,i,json.dumps(dict(
                activation_exact=r["activation"]["bitwise_exact"],mlp_exact=r["full_mlp"]["bitwise_exact"],
                gate_speedup=r["gate_activation_timing"]["bracketed_speedup"],
                mlp_speedup=r["full_mlp_timing"]["bracketed_speedup"])),flush=True)
            mlp._packed_gate_up_enabled=False
            del ref;gc.collect();torch.cuda.empty_cache()
        report["gpu_after"]=gpu_snapshot()
        return report
    finally:
        configure_packed_gate_up(model,False)
        del panels; gc.collect();torch.cuda.empty_cache()
