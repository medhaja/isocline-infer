"""INT8 fused vocabulary shortlist + original FP16 weight rescoring.

Four actual direct-GQA hidden panels per case; two reversed timing sweeps.
Compare raw and smoothed INT8 screening with 16/64 shortlisted tokens.
Report observed parity separately from experimental screen clearance.
No fallback implementation and no serving dispatch or exactness claim.
"""
import gc
import json

from benchmarks.run_linux_greedy_head import main,bracket,rank,winner_metrics
from benchmarks.run_gpu_roofline import event_timings,gpu_snapshot

TEST_TILES=((32,128,64,4,3),(64,128,64,4,3),(32,256,64,8,3))
SHORTLISTS=(16,64)


def screened_metrics(torch,logits,ids,scores,clear):
    m=winner_metrics(torch,logits,ids,scores)
    if clear.shape!=ids.shape or clear.dtype!=torch.bool:
        raise ValueError("Invalid shortlist screen output")
    m["screen_clear"]=int(clear.sum())
    m["screen_uncertain"]=int((~clear).sum())
    m["clear_mismatches"]=int(((ids!=logits.argmax(dim=-1))&clear).sum())
    return m


def numerical_gate(panels,*,require_clear):
    return len(panels)==4 and all(p.get("finite") is True and p.get("exact_ids") is True
               and p.get("max_score_error",float("inf"))<=.03125
               and p.get("clear_mismatches")==0
               and (not require_clear or p.get("screen_uncertain") == 0) for p in panels)


def observed_rank(sweeps):
    copied=[]
    for s in sweeps:
        copied.append(dict(candidates={k:dict(r,qualified_numerics=r.get("observed_parity") is True)
                                      for k,r in s["candidates"].items()}))
    return rank(copied)


def make_runner(torch,model,model_path):
    from isocline_infer.kernels.shortlist_greedy_head import prepare_weight,shortlisted_head
    from isocline_infer.models.w8a8_smoothing import calibrate
    weight=model.lm_head.weight
    scales,calibration=calibrate(model,model_path,"smooth_head")
    input_scale=scales["head"]
    with torch.no_grad():
        bundles={"raw":(prepare_weight(weight),None),
                 "smooth":(prepare_weight(weight,input_scale),input_scale.reciprocal().contiguous())}
    bytes_=sum(t.numel()*t.element_size() for digits,inv in bundles.values()
                for t in digits+(() if inv is None else (inv,)))
    meta=dict(calibration=calibration,additional_quantized_bytes=bytes_)
    variants={f"{kind}_{'_'.join(map(str,tile))}_top{k}":(kind,tile,k)
              for kind in bundles for tile in TEST_TILES for k in SHORTLISTS}

    def run_case(torch,model,panels,repeats,report,persist):
        refs=[model.lm_head(x) for x in panels]
        if len(panels)!=4 or any(not bool(torch.isfinite(r).all()) for r in refs):
            raise RuntimeError("Expected four finite real activation panels")
        report["head_only"]=event_timings(torch,lambda:model.lm_head(panels[0]),repeats,
                                           graph=True,label="shortlist_head_only")
        report["argmax_only"]=event_timings(torch,lambda:refs[0].argmax(-1),repeats,
                                             graph=True,label="shortlist_argmax_only")
        report["sweeps"]=[]
        def compute(x,config,*,return_kernel=False):
            kind,tile,k=config
            digits,inv=bundles[kind]
            return shortlisted_head(x,weight,digits,inverse_scale=inv,tile=tile,
                                     shortlist=k,return_kernel=return_kernel)
        # Compile before timing brackets and prewarm the reference path.
        report["prime_errors"]={}
        for name,config in variants.items():
            try:
                compute(panels[0],config)
                torch.cuda.synchronize()
            except Exception as exc:
                torch.cuda.synchronize()
                report["prime_errors"][name]=repr(exc)
        gc.collect();torch.cuda.empty_cache()
        persist()
        for i,order in enumerate((list(variants),list(reversed(variants)))):
            x=panels[i*2]
            ref_fn=lambda:model.lm_head(x).argmax(-1)
            event_timings(torch,ref_fn,64,graph=True,label="shortlist_prime")
            sweep=dict(panel=i*2,reference_before=event_timings(torch,ref_fn,repeats,
                graph=True,label="shortlist_ref"),candidates={},gpu_before=gpu_snapshot())
            report["sweeps"].append(sweep)
            for name in order:
                config=variants[name]
                r=dict(kind=config[0],tile=config[1],shortlist=config[2],status="pending")
                sweep["candidates"][name]=r
                try:
                    r["panels"]=[screened_metrics(torch,ref,*compute(p,config)) for p,ref in zip(panels,refs)]
                    _,_,_,compiled=compute(x,config,return_kernel=True)
                    ptx=compiled.asm.get("ptx","")
                    r["int8_mma_ptx"]="mma.sync" in ptx and "s8" in ptx
                    r["observed_parity"]=r["int8_mma_ptx"] and numerical_gate(r["panels"],require_clear=False)
                    r["qualified_numerics"]=r["int8_mma_ptx"] and numerical_gate(r["panels"],require_clear=True)
                    baseline=torch.cuda.memory_allocated()
                    torch.cuda.reset_peak_memory_stats()
                    r["timing"]=event_timings(torch,lambda:compute(x,config),repeats,graph=True,label=name)
                    r["peak_extra_allocated_mib"]=max(0,torch.cuda.max_memory_allocated()-baseline)/2**20
                    r["status"]="ok"
                except Exception as exc:
                    torch.cuda.synchronize()
                    r.update(status="unavailable",error=repr(exc))
                print("SHORTLIST",report["batch"],report["context"],i,name,r["status"],
                      r.get("timing",{}).get("median_ms"),
                      [(p.get("mismatches"),p["screen_uncertain"],p["clear_mismatches"])
                       for p in r.get("panels",[])],flush=True)
                persist()
                gc.collect();torch.cuda.empty_cache()
            sweep["reference_after"]=event_timings(torch,ref_fn,repeats,graph=True,label="shortlist_ref_after")
            for r in sweep["candidates"].values():
                if r["status"]=="ok":
                    r["comparison"]=bracket(sweep["reference_before"],sweep["reference_after"],r["timing"])
            sweep["gpu_after"]=gpu_snapshot()
            persist()
        report["ranked"]=rank(report["sweeps"])
        report["observed_parity_only_ranked"]=observed_rank(report["sweeps"])
        print("SHORTLIST_RANKED",report["batch"],report["context"],
              json.dumps(dict(all_clear=report["ranked"],observed_only=report["observed_parity_only_ranked"])),
              flush=True)
    return run_case,meta


if __name__=="__main__":
    main(scope=__doc__,prepare_runner=make_runner,report_name="shortlist_head.json",panel_count=4)
