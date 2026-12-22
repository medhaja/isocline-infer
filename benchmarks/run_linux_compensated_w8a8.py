"""SM86 compensated integer MLP experiment, real hidden activations.

Compare ordinary smoothed W8A8 to activation-only, weight-only and
two-sided INT8 residual compensation, across two actual decode steps and
three Qwen layers. Require both speed and dramatically improved local
error before considering full model integration; no dispatch changes.
"""
from benchmarks.run_linux_fused_mlp import benchmark_stage, rank_stage, main

TEST_TILES=((32,64,64,4,3),(64,64,64,4,3),(64,64,64,8,2))
MODES=("activation","weight","both")
CONTROL="w8a8_control"


def rank(layers,stage):
    result=rank_stage(layers,stage)
    result["local_accuracy_speed_candidates"]=[]
    if not layers or any(len(l[stage]["sweeps"])!=2 for l in layers):
        return result
    sweeps=[s for l in layers for s in l[stage]["sweeps"]]
    for row in result["w8a8_speed_only"]:
        name=row["name"]
        if not name.startswith("compensated_"):
            continue
        # Fail closed for missing or unsuccessful controls and compare the
        # same panel, layer and sweep, not different average errors.
        if any(s["candidates"].get(CONTROL,{}).get("status")!="ok" for s in sweeps):
            continue
        ratios=[]
        qualifies=True
        for s in sweeps:
            ref=s["candidates"][CONTROL]["panels"]
            cand=s["candidates"][name]["panels"]
            if len(ref)!=2 or len(cand)!=2:
                qualifies=False;break
            for r,c in zip(ref,cand):
                er=r["mlp"]["relative_rmse"]
                ec=c["mlp"]["relative_rmse"]
                if (er<=0 or ec>er/4 or ec>.0025
                        or c["mlp"]["max_row_relative_rmse"]>.01
                        or c["mlp"]["min_cosine"]<.9999):
                    qualifies=False
                if er>0:
                    ratios.append(ec/er)
        if qualifies:
            result["local_accuracy_speed_candidates"].append(dict(row,max_error_fraction=max(ratios)))
    return result


def layer_case(torch,mlp,panels,scales,index,repeats,report,persist):
    from isocline_infer.kernels.w8a8_compensated import compensated,weight_digits
    from isocline_infer.kernels.w8a8_triton import quantize_weights
    from isocline_infer.kernels.w8a8_fused_swiglu import fused_gate_up
    from isocline_infer.kernels.w8a8_intmm import intmm
    from isocline_infer.models.swiglu_activation import swiglu_activation
    w=mlp._packed_gate_up_weight;dw=mlp.down_proj.weight
    gs,ds=(scales[f"{index}.{kind}"] for kind in ("gate_up","down"))
    gi,di=gs.reciprocal().contiguous(),ds.reciprocal().contiguous()
    gw,gsc=quantize_weights(w,input_scale=gs)
    qw,qsc=quantize_weights(dw,input_scale=ds)
    gdigits=weight_digits(w,gs);ddigits=weight_digits(dw,ds)
    gate_refs=[swiglu_activation(mlp.gate_proj(x),mlp.up_proj(x)) for x in panels]
    down_refs=[mlp.down_proj(x) for x in gate_refs]
    gate={CONTROL:("w8a8",lambda x:fused_gate_up(x,gw,gsc,inverse_scale=gi,tile=(64,64,64,4,3)))}
    down={CONTROL:("w8a8",lambda x:intmm(x,qw,qsc,inverse_scale=di))}
    for mode in MODES:
        for t in TEST_TILES:
            key=f"compensated_{mode}_{'_'.join(map(str,t))}"
            gate[key]=("w8a8",lambda x,t=t,m=mode:compensated(x,gdigits,inverse_scale=gi,
                                                              gate=True,tile=t,mode=m))
            down[key]=("w8a8",lambda x,t=t,m=mode:compensated(x,ddigits,inverse_scale=di,tile=t,mode=m))
    report["gate"]={};report["down"]={}
    report["compensated_cache_bytes"]=sum(t.numel()*t.element_size() for t in gdigits+ddigits)
    benchmark_stage(torch,mlp,"gate",panels,gate_refs,down_refs,gate,repeats,persist,report["gate"],prime=True)
    benchmark_stage(torch,mlp,"down",gate_refs,down_refs,down_refs,down,repeats,persist,report["down"],prime=True)


if __name__=="__main__":
    main(layer_runner=layer_case,ranker=rank,scope=__doc__)
